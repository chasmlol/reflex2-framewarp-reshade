#include "vulkan-external-image.hpp"
#include "latewarp-worker-protocol.hpp"
#include "worker-mouse.hpp"
#include <nvsdk_ngx.h>
#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <DirectXMath.h>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using external_image::check;
using namespace latewarp_worker;
using namespace DirectX;
constexpr VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
    | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
constexpr VkImageSubresourceRange colorRange{VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
constexpr auto textureCount = static_cast<size_t>(Texture::count);

HANDLE handle(uintptr_t value) { return reinterpret_cast<HANDLE>(value); }

struct Worker {
    VkInstance instance{};
    VkPhysicalDevice adapter{};
    VkDevice device{};
    VkQueue queue{};
    uint32_t family{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkBuffer matrix{};
    VkDeviceMemory matrixMemory{};
    XMFLOAT4X4* matrixMapping{};
    VkBuffer pixelReadback{};
    VkDeviceMemory pixelMemory{};
    VkQueryPool timestamps{};
    uint32_t timestampValidBits{};
    float timestampPeriod{};
    external_image::Semaphore ready, done;
    std::array<external_image::Image,textureCount> textures;
    std::array<VkImageView,textureCount> views{};
    std::array<NVSDK_NGX_Resource_VK,textureCount> resources{};
    HMODULE runtime{};
    bool ngxInitialized{};
    NVSDK_NGX_Parameter* parameters{};
    NVSDK_NGX_Handle* feature{};
    using Init = NVSDK_NGX_Result(*)(unsigned long long,const wchar_t*,VkInstance,VkPhysicalDevice,VkDevice,
        PFN_vkGetInstanceProcAddr,PFN_vkGetDeviceProcAddr,NVSDK_NGX_Version,const NVSDK_NGX_Parameter*);
    using Create = NVSDK_NGX_Result(*)(VkDevice,VkCommandBuffer,NVSDK_NGX_Feature,const NVSDK_NGX_Parameter*,NVSDK_NGX_Handle**);
    using Evaluate = NVSDK_NGX_Result(*)(VkCommandBuffer,const NVSDK_NGX_Handle*,const NVSDK_NGX_Parameter*,PFN_NVSDK_NGX_ProgressCallback_C);
    decltype(&NVSDK_NGX_VULKAN_Shutdown1) shutdown{};
    decltype(&NVSDK_NGX_VULKAN_DestroyParameters) destroyParameters{};
    decltype(&NVSDK_NGX_VULKAN_ReleaseFeature) release{};
    Evaluate evaluate{};
    uint32_t frameId{};

    template <typename T> T bind(const char* name) {
        auto entry = reinterpret_cast<T>(GetProcAddress(runtime,name));
        if (!entry) throw std::runtime_error(std::string("NGX export missing: ") + name);
        return entry;
    }

    static void ngxCheck(NVSDK_NGX_Result result, const char* operation) {
        if (result == NVSDK_NGX_Result_Success) return;
        char message[180];
        snprintf(message,sizeof message,"%s returned %#x",operation,unsigned(result));
        throw std::runtime_error(message);
    }

    void createDevice(const Exchange& config) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "Frame Warp Worker";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        instanceInfo.pApplicationInfo = &app;
        check(vkCreateInstance(&instanceInfo,nullptr,&instance),"create worker instance");
        uint32_t count{};
        check(vkEnumeratePhysicalDevices(instance,&count,nullptr),"enumerate worker adapters");
        std::vector<VkPhysicalDevice> adapters(count);
        check(vkEnumeratePhysicalDevices(instance,&count,adapters.data()),"read worker adapters");
        for (auto candidate : adapters) {
            VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
            VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,&id};
            vkGetPhysicalDeviceProperties2(candidate,&properties);
            if (properties.properties.vendorID == 0x10de && !memcmp(id.deviceUUID,config.adapterUuid,VK_UUID_SIZE)) {
                adapter=candidate;
                break;
            }
        }
        if (!adapter) throw std::runtime_error("Game adapter UUID is absent from the worker process");
        vkGetPhysicalDeviceQueueFamilyProperties(adapter,&count,nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(adapter,&count,families.data());
        for (; family < count; ++family) {
            constexpr auto flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
            if ((families[family].queueFlags & flags) == flags) break;
        }
        if (family == count) throw std::runtime_error("No worker graphics and compute queue");
        if (config.gpuTiming && families[family].timestampValidBits) {
            timestampValidBits=families[family].timestampValidBits;
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(adapter,&properties);
            timestampPeriod=properties.limits.timestampPeriod;
        }
        constexpr float priority=1.f;
        VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queueInfo.queueFamilyIndex=family; queueInfo.queueCount=1; queueInfo.pQueuePriorities=&priority;
        const char* extensions[]{VK_NVX_BINARY_IMPORT_EXTENSION_NAME,VK_NVX_IMAGE_VIEW_HANDLE_EXTENSION_NAME,
            VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME,
            VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME,VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME};
        VkPhysicalDeviceBufferDeviceAddressFeatures addresses{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        addresses.bufferDeviceAddress=VK_TRUE;
        VkPhysicalDeviceFeatures features{};
        features.shaderStorageImageWriteWithoutFormat=VK_TRUE;
        VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,&addresses};
        deviceInfo.queueCreateInfoCount=1; deviceInfo.pQueueCreateInfos=&queueInfo;
        deviceInfo.enabledExtensionCount=static_cast<uint32_t>(std::size(extensions));
        deviceInfo.ppEnabledExtensionNames=extensions; deviceInfo.pEnabledFeatures=&features;
        check(vkCreateDevice(adapter,&deviceInfo,nullptr,&device),"create worker device");
        vkGetDeviceQueue(device,family,0,&queue);
        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; poolInfo.queueFamilyIndex=family;
        check(vkCreateCommandPool(device,&poolInfo,nullptr,&pool),"create worker command pool");
        VkCommandBufferAllocateInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        commandInfo.commandPool=pool; commandInfo.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; commandInfo.commandBufferCount=1;
        check(vkAllocateCommandBuffers(device,&commandInfo,&cmd),"allocate worker command buffer");
        VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(device,&fenceInfo,nullptr,&fence),"create worker fence");
        if (timestampValidBits) {
            VkQueryPoolCreateInfo queries{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            queries.queryType=VK_QUERY_TYPE_TIMESTAMP; queries.queryCount=2;
            check(vkCreateQueryPool(device,&queries,nullptr,&timestamps),"create Frame Warp GPU timing queries");
        }
    }

    NVSDK_NGX_Resource_VK& resource(Texture texture) { return resources[static_cast<size_t>(texture)]; }

    void importResources(const Exchange& config) {
        ready.open(device,handle(config.inputReady));
        done.open(device,handle(config.outputReady));
        for (size_t index = 0; index < textureCount; ++index) {
            const auto& source = config.texture[index];
            if (!source.handle || !source.width || !source.height)
                throw std::runtime_error("Missing shared image metadata");
            const auto format = index == static_cast<size_t>(Texture::depth) ? VK_FORMAT_R32_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
            auto& image = textures[index];
            image.open(adapter,device,format,{source.width,source.height},usage,handle(source.handle),source.memoryType);
            VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            viewInfo.image=image.image; viewInfo.viewType=VK_IMAGE_VIEW_TYPE_2D; viewInfo.format=format;
            viewInfo.subresourceRange=colorRange;
            check(vkCreateImageView(device,&viewInfo,nullptr,&views[index]),"create worker image view");
            resources[index] = NVSDK_NGX_Create_ImageView_Resource_VK(views[index],image.image,colorRange,format,
                source.width,source.height,index == static_cast<size_t>(Texture::output));
        }
        VkBufferCreateInfo buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer.size=2*sizeof(XMFLOAT4X4);
        buffer.usage=VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT|VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        check(vkCreateBuffer(device,&buffer,nullptr,&matrix),"create worker matrix buffer");
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device,matrix,&requirements);
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags=VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo memory{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,&flags};
        memory.allocationSize=requirements.size;
        memory.memoryTypeIndex=external_image::findMemoryType(adapter,requirements.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkAllocateMemory(device,&memory,nullptr,&matrixMemory),"allocate matrix memory");
        check(vkBindBufferMemory(device,matrix,matrixMemory,0),"bind matrix memory");
        void* mapped{};
        check(vkMapMemory(device,matrixMemory,0,buffer.size,0,&mapped),"map matrix memory");
        matrixMapping=static_cast<XMFLOAT4X4*>(mapped);
        if (config.inspectPixels) {
            const auto& frame=config.texture[static_cast<size_t>(Texture::backbuffer)];
            VkBufferCreateInfo readback{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            readback.size=VkDeviceSize(frame.width)*frame.height*4*colorTextures.size();
            readback.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            check(vkCreateBuffer(device,&readback,nullptr,&pixelReadback),"create diagnostic pixel buffer");
            vkGetBufferMemoryRequirements(device,pixelReadback,&requirements);
            memory.pNext=nullptr;
            memory.allocationSize=requirements.size;
            memory.memoryTypeIndex=external_image::findMemoryType(adapter,requirements.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            check(vkAllocateMemory(device,&memory,nullptr,&pixelMemory),"allocate diagnostic pixel buffer");
            check(vkBindBufferMemory(device,pixelReadback,pixelMemory,0),"bind diagnostic pixel buffer");
        }
    }

    static constexpr std::array colorTextures{Texture::scene,Texture::backbuffer,Texture::ui,Texture::output};

    void copyDiagnosticPixels(const Exchange& job) const {
        const auto& frame=job.texture[static_cast<size_t>(Texture::backbuffer)];
        const VkDeviceSize bytes=VkDeviceSize(frame.width)*frame.height*4;
        VkMemoryBarrier available{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        available.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
        available.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,
            1,&available,0,nullptr,0,nullptr);
        for (size_t i=0;i<colorTextures.size();++i) {
            VkBufferImageCopy region{};
            region.bufferOffset=bytes*i;
            region.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};
            region.imageExtent={frame.width,frame.height,1};
            vkCmdCopyImageToBuffer(cmd,textures[static_cast<size_t>(colorTextures[i])].image,VK_IMAGE_LAYOUT_GENERAL,
                pixelReadback,1,&region);
        }
        available.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        available.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,
            1,&available,0,nullptr,0,nullptr);
    }

    void saveDiagnosticPixels(const Exchange& job) const {
        const auto& frame=job.texture[static_cast<size_t>(Texture::backbuffer)];
        const size_t bytes=size_t(frame.width)*frame.height*4;
        constexpr const wchar_t* names[]{L"scene.rgba",L"back.rgba",L"ui.rgba",L"warp.rgba"};
        void* mapping{};
        check(vkMapMemory(device,pixelMemory,0,bytes*colorTextures.size(),0,&mapping),"map diagnostic pixels");
        for (size_t i=0;i<colorTextures.size();++i) {
            const std::wstring path=std::wstring(job.logPath)+L"/"+names[i];
            if (auto* file=_wfopen(path.c_str(),L"wb")) {
                fwrite(static_cast<const uint8_t*>(mapping)+bytes*i,1,bytes,file);
                fclose(file);
            }
        }
        vkUnmapMemory(device,pixelMemory);
    }

    void saveTiming(Exchange& job) const {
        if (!timestamps) return;
        uint64_t values[2]{};
        if (vkGetQueryPoolResults(device,timestamps,0,2,sizeof(values),values,sizeof(values[0]),VK_QUERY_RESULT_64_BIT)!=VK_SUCCESS)
            return;
        const uint64_t mask=timestampValidBits==64 ? UINT64_MAX : (uint64_t{1}<<timestampValidBits)-1;
        const auto ticks=(values[1]-values[0])&mask;
        const double microseconds=double(ticks)*timestampPeriod/1000.0;
        if (microseconds<INT32_MAX)
            InterlockedExchange(reinterpret_cast<volatile LONG*>(&job.lastGpuMicroseconds),static_cast<LONG>(microseconds));
    }

    void begin() const {
        check(vkResetCommandBuffer(cmd,0),"reset worker command buffer");
        VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        info.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cmd,&info),"begin worker command buffer");
    }

    void submit(bool shared) const {
        check(vkEndCommandBuffer(cmd),"end worker command buffer");
        check(vkResetFences(device,1,&fence),"reset worker fence");
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        const VkPipelineStageFlags stages=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        if (shared) {
            info.waitSemaphoreCount=1; info.pWaitSemaphores=&ready.semaphore; info.pWaitDstStageMask=&stages;
            info.signalSemaphoreCount=1; info.pSignalSemaphores=&done.semaphore;
        }
        info.commandBufferCount=1; info.pCommandBuffers=&cmd;
        check(vkQueueSubmit(queue,1,&info,fence),"submit worker command buffer");
    }

    void wait() const {
        if (vkWaitForFences(device,1,&fence,VK_TRUE,10'000'000'000ull) != VK_SUCCESS) {
            std::fputs("Frame Warp worker GPU fence timed out\n",stderr);
            std::quick_exit(2);
        }
    }

    void openNgx(const Exchange& config) {
        runtime=LoadLibraryExW(config.corePath,nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!runtime) throw std::runtime_error("Could not load the private signed NGX core");
        const auto init=bind<Init>("NVSDK_NGX_VULKAN_Init_Ext2");
        shutdown=bind<decltype(shutdown)>("NVSDK_NGX_VULKAN_Shutdown1");
        const auto getParams=bind<decltype(&NVSDK_NGX_VULKAN_GetCapabilityParameters)>("NVSDK_NGX_VULKAN_GetCapabilityParameters");
        destroyParameters=bind<decltype(destroyParameters)>("NVSDK_NGX_VULKAN_DestroyParameters");
        const auto create=bind<Create>("NVSDK_NGX_VULKAN_CreateFeature1");
        release=bind<decltype(release)>("NVSDK_NGX_VULKAN_ReleaseFeature");
        evaluate=bind<Evaluate>("NVSDK_NGX_VULKAN_EvaluateFeature");
        ngxCheck(init(231313132ull,config.logPath,instance,adapter,device,
            &vkGetInstanceProcAddr,&vkGetDeviceProcAddr,NVSDK_NGX_Version_API,nullptr),"initialize Vulkan NGX worker");
        ngxInitialized=true;
        ngxCheck(getParams(&parameters),"get worker NGX parameters");
        const auto& output=resource(Texture::output).Resource.ImageViewInfo;
        parameters->Set("Latewarp.Output.Width",output.Width);
        parameters->Set("Latewarp.Output.Height",output.Height);
        begin();
        ngxCheck(create(device,cmd,NVSDK_NGX_Feature_Reserved15,parameters,&feature),"create worker Latewarp feature");
        submit(false);
        wait();
    }

    void setTexture(const char* key,const char* rectangle,Texture texture) {
        auto& image=resource(texture);
        parameters->Set(key,static_cast<void*>(&image));
        const auto& size=image.Resource.ImageViewInfo;
        const std::pair<const char*,float> fields[]{{".Subrect.Base.X",0.f},{".Subrect.Base.Y",0.f},
            {".Subrect.Width",static_cast<float>(size.Width)},{".Subrect.Height",static_cast<float>(size.Height)}};
        for (const auto& [suffix,value] : fields) {
            char name[96];
            snprintf(name,sizeof name,"%s%s",rectangle,suffix);
            parameters->Set(name,value);
        }
    }

    void record(const Exchange& job) {
        XMFLOAT4X4 sourceView, targetView, sourceProjection, targetProjection;
        memcpy(&sourceView,job.sourceView,sizeof sourceView);
        memcpy(&targetView,job.targetView,sizeof targetView);
        memcpy(&sourceProjection,job.sourceProjection,sizeof sourceProjection);
        memcpy(&targetProjection,job.targetProjection,sizeof targetProjection);
        auto source=XMMatrixMultiply(XMLoadFloat4x4(&sourceView),XMLoadFloat4x4(&sourceProjection));
        auto target=XMMatrixMultiply(XMLoadFloat4x4(&targetView),XMLoadFloat4x4(&targetProjection));
        auto transform=XMMatrixMultiply(XMMatrixInverse(nullptr,target),source);
        XMFLOAT4X4 warpMatrix, inverse;
        XMStoreFloat4x4(&warpMatrix,transform);
        XMStoreFloat4x4(&inverse,XMMatrixInverse(nullptr,transform));
        for (const auto& row : warpMatrix.m)
            for (float value : row)
                if (!std::isfinite(value)) throw std::runtime_error("Invalid camera transform");
        matrixMapping[0]=warpMatrix;
        matrixMapping[1]=inverse;
        auto matrixResource=NVSDK_NGX_Create_Buffer_Resource_VK(matrix,2*sizeof(XMFLOAT4X4),false);
        begin();
        if (timestamps) {
            vkCmdResetQueryPool(cmd,timestamps,0,2);
            vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,timestamps,0);
        }
        for (auto& texture : textures)
            external_image::transferOwnership(cmd,texture.image,VK_QUEUE_FAMILY_EXTERNAL,family,0,
                VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
        setTexture("Output","Latewarp.Output",Texture::output);
        setTexture("Latewarp.HudlessColor","Latewarp.HudlessColor",Texture::scene);
        setTexture("Latewarp.Backbuffer","Latewarp.Backbuffer",Texture::backbuffer);
        setTexture("Latewarp.UIColorAlpha","Latewarp.UIColorAlpha",Texture::ui);
        setTexture("Depth","Latewarp.Depth",Texture::depth);
        parameters->Set("MotionVectors",static_cast<void*>(nullptr));
        parameters->Set("Latewarp.NoWarpMask",static_cast<void*>(nullptr));
        parameters->Set("Latewarp.MatrixBuffer",static_cast<void*>(&matrixResource));
        parameters->Set("Latewarp.PrevRenderedWorldToViewMatrix",static_cast<void*>(&sourceView));
        parameters->Set("Latewarp.PrevRenderedViewToClipMatrix",static_cast<void*>(&sourceProjection));
        parameters->Set("Latewarp.EvalFlags",0u);
        parameters->Set("Latewarp.UsePremultiplyUIAlpha",0u);
        parameters->Set("Latewarp.DepthInverted",job.invertedDepth);
        parameters->Set("Jitter.Offset.X",job.jitterX);
        parameters->Set("Jitter.Offset.Y",job.jitterY);
        parameters->Set("Latewarp.WorldToViewMatrix",static_cast<void*>(&sourceView));
        parameters->Set("Latewarp.ViewToClipMatrix",static_cast<void*>(&sourceProjection));
        parameters->Set("Latewarp.IsRenderedFrame",1u);
        parameters->Set("Latewarp.FrameID",++frameId);
        ngxCheck(evaluate(cmd,feature,parameters,nullptr),"register rendered image");
        VkMemoryBarrier interpass{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        interpass.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
        interpass.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0,1,&interpass,0,nullptr,0,nullptr);
        parameters->Set("Latewarp.WorldToViewMatrix",static_cast<void*>(&targetView));
        parameters->Set("Latewarp.ViewToClipMatrix",static_cast<void*>(&targetProjection));
        parameters->Set("Latewarp.IsRenderedFrame",0u);
        parameters->Set("Latewarp.FrameID",++frameId);
        ngxCheck(evaluate(cmd,feature,parameters,nullptr),"evaluate worker Frame Warp");
        if (timestamps) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timestamps,1);
        if (pixelReadback) copyDiagnosticPixels(job);
        for (auto& texture : textures)
            external_image::transferOwnership(cmd,texture.image,family,VK_QUEUE_FAMILY_EXTERNAL,
                VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT,0);
    }

    ~Worker() {
        if (feature) release(feature);
        if (parameters) destroyParameters(parameters);
        if (ngxInitialized) shutdown(device);
        if (runtime) FreeLibrary(runtime);
        if (matrixMapping) vkUnmapMemory(device,matrixMemory);
        if (matrix) vkDestroyBuffer(device,matrix,nullptr);
        if (matrixMemory) vkFreeMemory(device,matrixMemory,nullptr);
        if (pixelReadback) vkDestroyBuffer(device,pixelReadback,nullptr);
        if (pixelMemory) vkFreeMemory(device,pixelMemory,nullptr);
        for (size_t i = 0; i < textureCount; ++i) {
            if (views[i]) vkDestroyImageView(device,views[i],nullptr);
            auto& image=textures[i];
            if (image.image) vkDestroyImage(device,image.image,nullptr);
            if (image.memory) vkFreeMemory(device,image.memory,nullptr);
            image.image={}; image.memory={};
        }
        for (auto* semaphore : {&ready,&done}) {
            if (semaphore->semaphore) vkDestroySemaphore(device,semaphore->semaphore,nullptr);
            semaphore->semaphore={};
        }
        if (fence) vkDestroyFence(device,fence,nullptr);
        if (timestamps) vkDestroyQueryPool(device,timestamps,nullptr);
        if (pool) vkDestroyCommandPool(device,pool,nullptr);
        if (device) vkDestroyDevice(device,nullptr);
        if (instance) vkDestroyInstance(instance,nullptr);
    }
};

void send(Exchange& config,State state,uint32_t status=0) {
    config.status=status;
    config.state=state;
    MemoryBarrier();
    SetEvent(handle(config.response));
}
}

int main(int argc,char** argv) {
    if (argc != 2) return 2;
    HANDLE mapping{};
    Exchange* config{};
    HANDLE parent{};
    try {
        mapping=handle(std::stoull(argv[1]));
        config=static_cast<Exchange*>(MapViewOfFile(mapping,FILE_MAP_READ|FILE_MAP_WRITE,0,0,sizeof(Exchange)));
        if (!config || config->version != protocolVersion) throw std::runtime_error("Incompatible worker exchange");
        parent=OpenProcess(SYNCHRONIZE,FALSE,config->parentProcessId);
        if (!parent) throw std::runtime_error("Could not observe the worker parent process");
        Worker worker;
        worker.createDevice(*config);
        worker.importResources(*config);
        worker.openNgx(*config);
        MouseSink mouse;
        mouse.start(*config);
        send(*config,State::ready);
        const HANDLE events[]{parent,handle(config->stop),handle(config->request)};
        for (;;) {
            const auto event = WaitForMultipleObjects(static_cast<DWORD>(std::size(events)),events,FALSE,INFINITE);
            if (event == WAIT_OBJECT_0 || event == WAIT_OBJECT_0+1) break;
            if (event != WAIT_OBJECT_0+2) throw std::runtime_error("Frame Warp worker wait failed");
            MemoryBarrier();
            worker.record(*config);
            worker.submit(true);
            send(*config,State::submitted);
            worker.wait();
            worker.saveTiming(*config);
            if (worker.pixelReadback) worker.saveDiagnosticPixels(*config);
        }
    } catch (const std::exception& error) {
        if (config) {
            snprintf(config->error,sizeof config->error,"%s",error.what());
            send(*config,State::failed,1);
        }
        std::fprintf(stderr,"%s\n",error.what());
        return 1;
    }
    CloseHandle(parent);
    UnmapViewOfFile(config);
    CloseHandle(mapping);
    return 0;
}
