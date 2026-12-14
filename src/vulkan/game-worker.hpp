#pragma once

#include "vulkan-external-image.hpp"
#include "latewarp-worker-client.hpp"
#include "native-device.hpp"
#include "game-worker-shader.hpp"
#include <memory>
#include <atomic>
#include <DirectXMath.h>
#include <unordered_map>

namespace game_worker {
using namespace latewarp_worker;
using namespace DirectX;
using external_image::check;

inline void log(const char* message) {
    reshade::log::message(reshade::log::level::info,message);
}

struct PresentFeedback {
    std::atomic_uint64_t warped{},generated{},busy{};
    std::atomic_uint64_t lastWarpMs{};
    std::atomic_uint lastBatchSize{};
    std::atomic_bool failed{};
};

inline std::wstring environmentPath(const wchar_t* key) {
    wchar_t value[2048]{};
    const auto length=GetEnvironmentVariableW(key,value,static_cast<DWORD>(std::size(value)));
    if (!length || length>=std::size(value)) throw std::runtime_error("Missing Frame Warp worker path");
    return value;
}

class Capture {
    static constexpr VkImageUsageFlags usage=VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT
        |VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_STORAGE_BIT;
    static constexpr size_t count=static_cast<size_t>(Texture::count);
    static constexpr VkImageSubresourceRange color{VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    static constexpr VkImageSubresourceRange depthStencil{VK_IMAGE_ASPECT_DEPTH_BIT|VK_IMAGE_ASPECT_STENCIL_BIT,0,1,0,1};
    std::array<external_image::Image,count> images;
    std::array<VkImageView,count> views{};
    external_image::Semaphore ready,done;
    std::unique_ptr<Client> worker;
    VkDevice device{};
    VkQueue queue{};
    uint32_t family{};
    VkExtent2D extent{},depthExtent{};
    VkCommandPool pool{};
    VkCommandBuffer commands[2]{};
    VkFence reusable{};
    VkQueryPool timestamps{};
    uint32_t timestampValidBits{};
    double timestampPeriod{};
    double captureGpuMicroseconds{},outputGpuMicroseconds{};
    VkSemaphore captured{};
    std::unordered_map<VkImage,VkSemaphore> presentSignals;
    bool submittedCapture{},submittedOutput{},disabled{},inspectPixels{},reconstructScene{};
    uint64_t completed{},skipped{};
    double handoffMilliseconds{};
    VkDescriptorSetLayout descriptorLayout{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    VkSampler sampler{};
    PFN_vkCmdPushDescriptorSetKHR pushDescriptors{};

    external_image::Image& image(Texture key) { return images[static_cast<size_t>(key)]; }
    static VkImage native(const sl::Resource& resource) { return static_cast<VkImage>(resource.native); }

    void createPipeline() {
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.minFilter=si.magFilter=VK_FILTER_NEAREST;
        check(vkCreateSampler(device,&si,nullptr,&sampler),"create capture sampler");
        std::array<VkDescriptorSetLayoutBinding,7> bindings{};
        for (uint32_t i=0;i<bindings.size();++i) {
            const auto type=i<3 || i==6 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            bindings[i]={i,type,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        }
        VkDescriptorSetLayoutCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        di.flags=VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        di.bindingCount=static_cast<uint32_t>(bindings.size());
        di.pBindings=bindings.data();
        check(vkCreateDescriptorSetLayout(device,&di,nullptr,&descriptorLayout),"create capture descriptor layout");
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount=1; li.pSetLayouts=&descriptorLayout;
        const VkPushConstantRange parameters{VK_SHADER_STAGE_COMPUTE_BIT,0,2*sizeof(uint32_t)};
        li.pushConstantRangeCount=1; li.pPushConstantRanges=&parameters;
        check(vkCreatePipelineLayout(device,&li,nullptr,&layout),"create capture pipeline layout");
        VkShaderModuleCreateInfo siModule{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        siModule.codeSize=sizeof(gameWorkerShader);
        siModule.pCode=gameWorkerShader;
        VkShaderModule shader{};
        check(vkCreateShaderModule(device,&siModule,nullptr,&shader),"create capture shader");
        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pi.layout=layout;
        pi.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        pi.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;
        pi.stage.module=shader;
        pi.stage.pName="main";
        const auto result=vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&pi,nullptr,&pipeline);
        vkDestroyShaderModule(device,shader,nullptr);
        check(result,"create capture pipeline");
        pushDescriptors=external_image::deviceFunction<PFN_vkCmdPushDescriptorSetKHR>(device,"vkCmdPushDescriptorSetKHR");
    }

    static void barrier(VkCommandBuffer cmd,VkImage target,VkImageLayout before,VkImageLayout after,
        VkImageSubresourceRange range,VkAccessFlags src,VkAccessFlags dst) {
        VkImageMemoryBarrier transition{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        transition.srcAccessMask=src; transition.dstAccessMask=dst;
        transition.oldLayout=before; transition.newLayout=after;
        transition.srcQueueFamilyIndex=transition.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
        transition.image=target;
        transition.subresourceRange=range;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,
            0,nullptr,0,nullptr,1,&transition);
    }

    void blit(VkCommandBuffer cmd,VkImage source,VkImageLayout from,VkImage target,VkImageLayout to) const {
        VkImageBlit region{};
        region.srcSubresource=region.dstSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};
        region.srcOffsets[1]=region.dstOffsets[1]={static_cast<int32_t>(extent.width),static_cast<int32_t>(extent.height),1};
        vkCmdBlitImage(cmd,source,from,target,to,1,&region,VK_FILTER_NEAREST);
    }

    void recordCapture(VkImage back,const sl::Resource& scene,const sl::Resource& ui,const sl::Resource& depth,
        bool generated) {
        const auto cmd=commands[0];
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cmd,&begin),"begin game capture");
        if (timestamps) {
            vkCmdResetQueryPool(cmd,timestamps,0,4);
            vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,timestamps,0);
        }
        for (size_t i=0;i<images.size();++i) {
            if (!submittedOutput) {
                barrier(cmd,images[i].image,VK_IMAGE_LAYOUT_UNDEFINED,VK_IMAGE_LAYOUT_GENERAL,color,0,
                    VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT);
            } else if (i!=static_cast<size_t>(Texture::output)) {
                external_image::transferOwnership(cmd,images[i].image,VK_QUEUE_FAMILY_EXTERNAL,family,0,
                    VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT);
            }
        }
        barrier(cmd,back,VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,color,0,VK_ACCESS_TRANSFER_READ_BIT);
        blit(cmd,back,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,image(Texture::backbuffer).image,VK_IMAGE_LAYOUT_GENERAL);
        barrier(cmd,back,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,color,VK_ACCESS_TRANSFER_READ_BIT,0);
        barrier(cmd,image(Texture::backbuffer).image,VK_IMAGE_LAYOUT_GENERAL,VK_IMAGE_LAYOUT_GENERAL,color,
            VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT);
        const sl::Resource* sources[]{&scene,&ui,&depth};
        const VkImageSubresourceRange ranges[]{color,color,depthStencil};
        VkDescriptorImageInfo resources[7]{};
        VkWriteDescriptorSet writes[7]{};
        const VkDescriptorImageInfo backInfo{sampler,views[static_cast<size_t>(Texture::backbuffer)],VK_IMAGE_LAYOUT_GENERAL};
        const bool hasUi=scene.native && ui.native;
        for (uint32_t i=0;i<3;++i) {
            const auto* input=sources[i];
            if (hasUi || i==2) {
                const auto sourceLayout=static_cast<VkImageLayout>(input->state);
                barrier(cmd,native(*input),sourceLayout,sourceLayout,ranges[i],VK_ACCESS_MEMORY_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT);
                resources[i]={sampler,static_cast<VkImageView>(input->view),sourceLayout};
            } else {
                resources[i]=backInfo;
            }
            const auto key=i==0 ? Texture::scene : i==1 ? Texture::ui : Texture::depth;
            resources[i+3]={VK_NULL_HANDLE,views[static_cast<size_t>(key)],VK_IMAGE_LAYOUT_GENERAL};
        }
        resources[6]=backInfo;
        for (uint32_t i=0;i<7;++i) {
            writes[i]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstBinding=i;
            writes[i].descriptorCount=1;
            writes[i].descriptorType=i<3 || i==6 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[i].pImageInfo=&resources[i];
        }
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
        pushDescriptors(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,7,writes);
        const uint32_t parameters[]{hasUi,reconstructScene && generated};
        vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(parameters),parameters);
        vkCmdDispatch(cmd,((std::max)(extent.width,depthExtent.width)+15)/16,
            ((std::max)(extent.height,depthExtent.height)+15)/16,1);
        for (const auto& shared:images)
            external_image::transferOwnership(cmd,shared.image,family,VK_QUEUE_FAMILY_EXTERNAL,
                VK_ACCESS_MEMORY_WRITE_BIT|VK_ACCESS_MEMORY_READ_BIT,0);
        if (timestamps) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timestamps,1);
        check(vkEndCommandBuffer(cmd),"end game capture");
    }

    void recordOutput(VkImage back) {
        const auto cmd=commands[1];
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cmd,&begin),"begin game output");
        if (timestamps) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,timestamps,2);
        const auto warped=image(Texture::output).image;
        external_image::transferOwnership(cmd,warped,VK_QUEUE_FAMILY_EXTERNAL,family,0,VK_ACCESS_TRANSFER_READ_BIT);
        barrier(cmd,back,VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,color,0,VK_ACCESS_TRANSFER_WRITE_BIT);
        blit(cmd,warped,VK_IMAGE_LAYOUT_GENERAL,back,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        barrier(cmd,back,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,color,VK_ACCESS_TRANSFER_WRITE_BIT,0);
        if (timestamps) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timestamps,3);
        check(vkEndCommandBuffer(cmd),"end game output");
    }

    void setCamera(const sl::Constants& camera,float yaw,float pitch) {
        const auto r=camera.cameraRight,u=camera.cameraUp,f=camera.cameraFwd;
        const auto source=XMMatrixSet(r.x,u.x,f.x,0,r.y,u.y,f.y,0,r.z,u.z,f.z,0,0,0,0,1);
        XMFLOAT4X4 view{},target{};
        XMStoreFloat4x4(&view,source);
        XMStoreFloat4x4(&target,XMMatrixMultiply(source,XMMatrixMultiply(XMMatrixRotationY(yaw),XMMatrixRotationX(pitch))));
        auto& x=*worker->exchange;
        memcpy(x.sourceView,view.m,sizeof(x.sourceView));
        memcpy(x.targetView,target.m,sizeof(x.targetView));
        memcpy(x.sourceProjection,&camera.cameraViewToClip,sizeof(x.sourceProjection));
        memcpy(x.targetProjection,x.sourceProjection,sizeof(x.targetProjection));
        x.jitterX=camera.jitterOffset.x;
        x.jitterY=camera.jitterOffset.y;
        x.invertedDepth=camera.depthInverted==sl::Boolean::eTrue;
    }

    void readGpuTiming() {
        if (!timestamps || !submittedOutput) return;
        uint64_t values[4]{};
        if (vkGetQueryPoolResults(device,timestamps,0,4,sizeof(values),values,sizeof(values[0]),VK_QUERY_RESULT_64_BIT)!=VK_SUCCESS)
            return;
        const uint64_t mask=timestampValidBits==64 ? UINT64_MAX : (uint64_t{1}<<timestampValidBits)-1;
        captureGpuMicroseconds=double((values[1]-values[0])&mask)*timestampPeriod/1000.0;
        outputGpuMicroseconds=double((values[3]-values[2])&mask)*timestampPeriod/1000.0;
    }

public:
    void initialize(VkDevice target,VkQueue presentQueue,uint32_t queueFamily,
        VkExtent2D size,VkExtent2D depthSize,bool followMouse) {
        const auto bridge=GetModuleHandleW(L"FrameWarpDeviceBridge.dll");
        auto getBinding=reinterpret_cast<GetFrameWarpDeviceInfo>(GetProcAddress(bridge,"FrameWarpGetDeviceInfo"));
        FrameWarpDeviceInfo binding{};
        if (!getBinding || !getBinding(target,&binding)) throw std::runtime_error("No native Frame Warp game device binding");
        device=target; queue=presentQueue; family=queueFamily; extent=size; depthExtent=depthSize;
        auto getProperties=reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            binding.instanceProc(binding.instance,"vkGetPhysicalDeviceProperties2"));
        auto getMemoryProperties=reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            binding.instanceProc(binding.instance,"vkGetPhysicalDeviceMemoryProperties"));
        auto getImageProperties=reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
            binding.instanceProc(binding.instance,"vkGetPhysicalDeviceImageFormatProperties2"));
        if (!getProperties || !getMemoryProperties || !getImageProperties)
            throw std::runtime_error("Game Vulkan adapter property queries are unavailable");
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,&id};
        getProperties(binding.physical,&props);
        if (const auto getFamilies=reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            binding.instanceProc(binding.instance,"vkGetPhysicalDeviceQueueFamilyProperties"))) {
            uint32_t count{};
            getFamilies(binding.physical,&count,nullptr);
            std::vector<VkQueueFamilyProperties> queues(count);
            getFamilies(binding.physical,&count,queues.data());
            if (family<count) {
                timestampValidBits=queues[family].timestampValidBits;
                timestampPeriod=props.properties.limits.timestampPeriod;
            }
        }
        if (timestampValidBits) {
            VkQueryPoolCreateInfo queries{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            queries.queryType=VK_QUERY_TYPE_TIMESTAMP;
            queries.queryCount=4;
            if (vkCreateQueryPool(device,&queries,nullptr,&timestamps)!=VK_SUCCESS) timestamps=nullptr;
        }
        VkPhysicalDeviceMemoryProperties memoryProperties{};
        getMemoryProperties(binding.physical,&memoryProperties);

        Exchange settings;
        memcpy(settings.adapterUuid,id.deviceUUID,sizeof(settings.adapterUuid));
        const auto core=environmentPath(L"LW_NGX_CORE"), executable=environmentPath(L"LW_WORKER_EXE");
        const auto logs=environmentPath(L"__NGX_LOG_PATH_OVERRIDE");
        wcscpy_s(settings.corePath,core.c_str());
        wcscpy_s(settings.logPath,logs.c_str());
        inspectPixels=GetEnvironmentVariableW(L"LW_INSPECT_PIXELS",nullptr,0)>0;
        reconstructScene=GetEnvironmentVariableW(L"LW_RECONSTRUCT_SCENE",nullptr,0)>0;
        settings.inspectPixels=inspectPixels;
        settings.gpuTiming=true;
        settings.lateMouseInput=followMouse;
        std::array<WinHandle,count> handles;
        for (size_t i=0;i<count;++i) {
            const bool isDepth=i==static_cast<size_t>(Texture::depth);
            const auto format=isDepth ? VK_FORMAT_R32_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
            const auto dimensions=isDepth ? depthExtent : extent;
            auto& shared=images[i];
            shared.open(binding.physical,device,format,dimensions,usage,nullptr,0,getImageProperties,&memoryProperties);
            handles[i].value=shared.exportHandle();
            settings.texture[i]={reinterpret_cast<uintptr_t>(handles[i].value),dimensions.width,dimensions.height,shared.memoryType};
            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image=shared.image; vi.viewType=VK_IMAGE_VIEW_TYPE_2D; vi.format=format; vi.subresourceRange=color;
            check(vkCreateImageView(device,&vi,nullptr,&views[i]),"create game shared image view");
        }
        ready.open(device); done.open(device);
        WinHandle readyHandle(ready.exportHandle()),doneHandle(done.exportHandle());
        settings.inputReady=reinterpret_cast<uintptr_t>(readyHandle.value);
        settings.outputReady=reinterpret_cast<uintptr_t>(doneHandle.value);
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pi.queueFamilyIndex=family;
        check(vkCreateCommandPool(device,&pi,nullptr,&pool),"create game capture command pool");
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool=pool; ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount=2;
        check(vkAllocateCommandBuffers(device,&ai,commands),"allocate game capture command buffers");
        VkSemaphoreCreateInfo semaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        check(vkCreateSemaphore(device,&semaphoreInfo,nullptr,&captured),"create capture fallback semaphore");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(device,&fi,nullptr,&reusable),"create capture reuse fence");
        createPipeline();
        worker=std::make_unique<Client>();
        worker->launch(executable,settings);
    }

    Exchange* mouseExchange() {
        return worker->exchange->lateMouseInput==2 ? worker->exchange : nullptr;
    }

    VkResult present(VkQueue current,const VkPresentInfoKHR* presentInfo,PFN_vkQueuePresentKHR next,VkImage back,
        VkExtent2D size,const sl::Constants& camera,const sl::Resource& scene,const sl::Resource& depth,const sl::Resource& ui,
        uint32_t ordinal,uint32_t batchSize,uint32_t frameId,float yaw,float pitch,PresentFeedback& feedback) {
        if (disabled || (inspectPixels && submittedCapture) || current!=queue
            || size.width!=extent.width || size.height!=extent.height
            || depth.width!=depthExtent.width || depth.height!=depthExtent.height) return next(current,presentInfo);
        if (submittedOutput && vkGetFenceStatus(device,reusable)!=VK_SUCCESS) {
            ++skipped;
            ++feedback.busy;
            return next(current,presentInfo);
        }
        readGpuTiming();
        VkSemaphore finished{};
        try {
            auto& signal=presentSignals[back];
            if (!signal) {
                VkSemaphoreCreateInfo semaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
                check(vkCreateSemaphore(device,&semaphoreInfo,nullptr,&signal),"create backbuffer present semaphore");
            }
            finished=signal;
            for (auto cmd:commands) check(vkResetCommandBuffer(cmd,0),"reset game capture command buffer");
            check(vkResetFences(device,1,&reusable),"reset capture reuse fence");
            recordCapture(back,scene,ui,depth,ordinal && ordinal<batchSize);
            recordOutput(back);
            setCamera(camera,yaw,pitch);
        } catch (const std::exception& error) {
            disabled=true;
            feedback.failed=true;
            log(error.what());
            return next(current,presentInfo);
        }
        const VkSemaphore firstSignals[]{ready.semaphore,captured};
        std::vector<VkPipelineStageFlags> stages(presentInfo->waitSemaphoreCount,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.waitSemaphoreCount=presentInfo->waitSemaphoreCount;
        submit.pWaitSemaphores=presentInfo->pWaitSemaphores;
        submit.pWaitDstStageMask=stages.data();
        submit.commandBufferCount=1;
        submit.pCommandBuffers=&commands[0];
        submit.signalSemaphoreCount=2;
        submit.pSignalSemaphores=firstSignals;
        const auto submitted=vkQueueSubmit(current,1,&submit,VK_NULL_HANDLE);
        if (submitted!=VK_SUCCESS) return submitted;
        submittedCapture=true;
        VkPresentInfoKHR replacement=*presentInfo;
        replacement.waitSemaphoreCount=1;
        replacement.pWaitSemaphores=&captured;
        bool useWarpedOutput=false;
        try {
            LARGE_INTEGER before{},after{},frequency{};
            QueryPerformanceFrequency(&frequency);
            QueryPerformanceCounter(&before);
            worker->requestFrame();
            if (worker->waitFor(State::submitted,120)) {
                QueryPerformanceCounter(&after);
                const VkPipelineStageFlags stages[]{VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};
                const VkSemaphore dependencies[]{done.semaphore,captured};
                submit.waitSemaphoreCount=2;
                submit.pWaitSemaphores=dependencies;
                submit.pWaitDstStageMask=stages;
                submit.pCommandBuffers=&commands[1];
                submit.signalSemaphoreCount=1;
                submit.pSignalSemaphores=&finished;
                const auto finalSubmit=vkQueueSubmit(current,1,&submit,reusable);
                if (finalSubmit!=VK_SUCCESS) return finalSubmit;
                submittedOutput=true;
                replacement.pWaitSemaphores=&finished;
                useWarpedOutput=true;
                handoffMilliseconds+=double(after.QuadPart-before.QuadPart)*1000.0/double(frequency.QuadPart);
                if (++completed<=4 || completed%120==0) {
                    char line[380];
                    const auto* chain=static_cast<const VkBaseInStructure*>(presentInfo->pNext);
                    const auto gpuMicroseconds=InterlockedCompareExchange(
                        reinterpret_cast<volatile LONG*>(&worker->exchange->lastGpuMicroseconds),0,0);
                    snprintf(line,sizeof line,
                        "[Vulkan Frame Warp] queued %llu warped presents, skipped %llu, average worker CPU handoff %.3f ms, previous GPU capture %.0f us worker %ld us output %.0f us, camera %u batch ordinal %u/%u pNext=%u yaw=%.5f pitch=%.5f",
                        static_cast<unsigned long long>(completed),static_cast<unsigned long long>(skipped),
                        handoffMilliseconds/double(completed),captureGpuMicroseconds,gpuMicroseconds,outputGpuMicroseconds,
                        frameId,ordinal,batchSize,
                        chain ? unsigned(chain->sType) : 0,yaw,pitch);
                    log(line);
                }
            } else {
                disabled=true;
                feedback.failed=true;
                log(worker->exchange->error[0] ? worker->exchange->error : "[Vulkan Frame Warp] worker missed the diagnostic deadline");
            }
        } catch (const std::exception& error) {
            disabled=true;
            feedback.failed=true;
            log(error.what());
        }
        const auto result=next(current,&replacement);
        if (useWarpedOutput && (result==VK_SUCCESS || result==VK_SUBOPTIMAL_KHR)) {
            ++feedback.warped;
            if (ordinal && ordinal<batchSize) ++feedback.generated;
            if (batchSize) feedback.lastBatchSize.store(batchSize,std::memory_order_relaxed);
            feedback.lastWarpMs.store(GetTickCount64(),std::memory_order_relaxed);
        }
        return result;
    }

    ~Capture() {
        if (!device) return;
        if (submittedCapture) vkQueueWaitIdle(queue);
        worker.reset();
        if (captured) vkDestroySemaphore(device,captured,nullptr);
        if (reusable) vkDestroyFence(device,reusable,nullptr);
        if (timestamps) vkDestroyQueryPool(device,timestamps,nullptr);
        for (const auto& [back,signal]:presentSignals) if (signal) vkDestroySemaphore(device,signal,nullptr);
        if (pool) vkDestroyCommandPool(device,pool,nullptr);
        if (pipeline) vkDestroyPipeline(device,pipeline,nullptr);
        if (layout) vkDestroyPipelineLayout(device,layout,nullptr);
        if (descriptorLayout) vkDestroyDescriptorSetLayout(device,descriptorLayout,nullptr);
        if (sampler) vkDestroySampler(device,sampler,nullptr);
        for (auto view:views) if (view) vkDestroyImageView(device,view,nullptr);
    }
};
}
