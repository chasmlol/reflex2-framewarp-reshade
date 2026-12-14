#include <cstring>
#define VK_NO_PROTOTYPES
#include "native-device.hpp"
#include <mutex>
#include <unordered_map>
#include <algorithm>
#include <vector>

namespace {
struct InstanceInfo { VkInstance instance; PFN_vkGetInstanceProcAddr next; };
struct QueueInfo { VkDevice device; uint32_t family; };
struct DeviceInfo {
    FrameWarpDeviceInfo binding;
    PFN_vkQueuePresentKHR present;
    PFN_vkSetLatencySleepModeNV setLatencySleepMode{};
    PFN_vkLatencySleepNV latencySleep{};
    FrameWarpReflexInfo reflex;
};
std::mutex guard;
std::unordered_map<void*,InstanceInfo> instances;
std::unordered_map<VkDevice,DeviceInfo> devices;
std::unordered_map<VkQueue,QueueInfo> queues;
PresentObserver presentObserver{};
void* key(void* handle) { return *static_cast<void**>(handle); }

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL instanceProc(VkInstance,const char*);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL deviceProc(VkDevice,const char*);

VKAPI_ATTR VkResult VKAPI_CALL createInstance(const VkInstanceCreateInfo* info, const VkAllocationCallbacks* alloc, VkInstance* instance) {
    auto* item = const_cast<VkLayerInstanceCreateInfo*>(static_cast<const VkLayerInstanceCreateInfo*>(info->pNext));
    while (item && (item->sType != VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO || item->function != VK_LAYER_LINK_INFO))
        item = const_cast<VkLayerInstanceCreateInfo*>(static_cast<const VkLayerInstanceCreateInfo*>(item->pNext));
    if (!item || !item->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
    const auto next = item->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    const auto function = reinterpret_cast<PFN_vkCreateInstance>(next(nullptr,"vkCreateInstance"));
    if (!function) return VK_ERROR_INITIALIZATION_FAILED;
    item->u.pLayerInfo = item->u.pLayerInfo->pNext;
    const auto result = function(info,alloc,instance);
    if (result == VK_SUCCESS) {
        std::lock_guard lock(guard);
        instances.emplace(key(*instance), InstanceInfo{*instance,next});
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL destroyInstance(VkInstance instance, const VkAllocationCallbacks* alloc) {
    PFN_vkGetInstanceProcAddr next{};
    {
        std::lock_guard lock(guard);
        const auto item = instances.find(key(instance));
        if (item == instances.end()) return;
        next = item->second.next;
        instances.erase(item);
    }
    reinterpret_cast<PFN_vkDestroyInstance>(next(instance,"vkDestroyInstance"))(instance,alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL createDevice(VkPhysicalDevice physical, const VkDeviceCreateInfo* info, const VkAllocationCallbacks* alloc, VkDevice* device) {
    auto* item = const_cast<VkLayerDeviceCreateInfo*>(static_cast<const VkLayerDeviceCreateInfo*>(info->pNext));
    while (item && (item->sType != VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO || item->function != VK_LAYER_LINK_INFO))
        item = const_cast<VkLayerDeviceCreateInfo*>(static_cast<const VkLayerDeviceCreateInfo*>(item->pNext));
    if (!item || !item->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
    FrameWarpDeviceInfo binding{};
    binding.physical = physical;
    binding.instanceProc = item->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    binding.deviceProc = item->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    for (auto* p = static_cast<const VkLayerDeviceCreateInfo*>(info->pNext); p;
        p = static_cast<const VkLayerDeviceCreateInfo*>(p->pNext))
        if (p->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && p->function == VK_LOADER_DATA_CALLBACK) {
            binding.setLoaderData = p->u.pfnSetDeviceLoaderData;
            break;
        }
    {
        std::lock_guard lock(guard);
        const auto instance = instances.find(key(physical));
        if (instance == instances.end()) return VK_ERROR_INITIALIZATION_FAILED;
        binding.instance = instance->second.instance;
    }
    const auto function = reinterpret_cast<PFN_vkCreateDevice>(binding.instanceProc(binding.instance,"vkCreateDevice"));
    if (!function) return VK_ERROR_INITIALIZATION_FAILED;
    item->u.pLayerInfo = item->u.pLayerInfo->pNext;
    VkDeviceCreateInfo adjusted = *info;
    std::vector<const char*> extensions;
    if (info->enabledExtensionCount)
        extensions.assign(info->ppEnabledExtensionNames,info->ppEnabledExtensionNames+info->enabledExtensionCount);
    const auto enumerate = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        binding.instanceProc(binding.instance,"vkEnumerateDeviceExtensionProperties"));
    uint32_t extensionCount{};
    if (enumerate && enumerate(physical,nullptr,&extensionCount,nullptr) == VK_SUCCESS) {
        std::vector<VkExtensionProperties> supported(extensionCount);
        if (enumerate(physical,nullptr,&extensionCount,supported.data()) == VK_SUCCESS) {
            for (const auto* name : {"VK_KHR_external_memory_win32","VK_KHR_external_semaphore_win32"}) {
                const auto matches = [name](const char* candidate) { return strcmp(name,candidate) == 0; };
                if (std::none_of(extensions.begin(),extensions.end(),matches)
                    && std::any_of(supported.begin(),supported.end(),[&](const auto& e){return matches(e.extensionName);}))
                    extensions.push_back(name);
            }
        }
    }
    adjusted.enabledExtensionCount=static_cast<uint32_t>(extensions.size());
    adjusted.ppEnabledExtensionNames=extensions.data();
    const auto result = function(physical,&adjusted,alloc,device);
    if (result == VK_SUCCESS) {
        const DeviceInfo dispatch{binding,
            reinterpret_cast<PFN_vkQueuePresentKHR>(binding.deviceProc(*device,"vkQueuePresentKHR")),
            reinterpret_cast<PFN_vkSetLatencySleepModeNV>(binding.deviceProc(*device,"vkSetLatencySleepModeNV")),
            reinterpret_cast<PFN_vkLatencySleepNV>(binding.deviceProc(*device,"vkLatencySleepNV"))};
        std::lock_guard lock(guard);
        devices.emplace(*device,dispatch);
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL destroyDevice(VkDevice device, const VkAllocationCallbacks* alloc) {
    PFN_vkGetDeviceProcAddr next{};
    {
        std::lock_guard lock(guard);
        const auto item = devices.find(device);
        if (item == devices.end()) return;
        next = item->second.binding.deviceProc;
        std::erase_if(queues,[device](const auto& entry){return entry.second.device == device;});
        devices.erase(item);
    }
    reinterpret_cast<PFN_vkDestroyDevice>(next(device,"vkDestroyDevice"))(device,alloc);
}

VKAPI_ATTR void VKAPI_CALL getDeviceQueue(VkDevice device, uint32_t family, uint32_t index, VkQueue* queue) {
    PFN_vkGetDeviceProcAddr next{};
    {
        std::lock_guard lock(guard);
        next = devices.at(device).binding.deviceProc;
    }
    reinterpret_cast<PFN_vkGetDeviceQueue>(next(device,"vkGetDeviceQueue"))(device,family,index,queue);
    if (*queue) {
        std::lock_guard lock(guard);
        queues.insert_or_assign(*queue, QueueInfo{device,family});
    }
}

VKAPI_ATTR void VKAPI_CALL getDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* info, VkQueue* queue) {
    PFN_vkGetDeviceProcAddr next{};
    {
        std::lock_guard lock(guard);
        next = devices.at(device).binding.deviceProc;
    }
    reinterpret_cast<PFN_vkGetDeviceQueue2>(next(device,"vkGetDeviceQueue2"))(device,info,queue);
    if (*queue) {
        std::lock_guard lock(guard);
        queues.insert_or_assign(*queue, QueueInfo{device,info->queueFamilyIndex});
    }
}

VKAPI_ATTR VkResult VKAPI_CALL queuePresent(VkQueue queue, const VkPresentInfoKHR* info) {
    QueueInfo binding{};
    PresentObserver callback{};
    PFN_vkQueuePresentKHR present{};
    {
        std::lock_guard lock(guard);
        const auto entry = queues.find(queue);
        if (entry == queues.end()) return VK_ERROR_INITIALIZATION_FAILED;
        binding = entry->second;
        present = devices.at(binding.device).present;
        callback = presentObserver;
    }
    if (!present) return VK_ERROR_EXTENSION_NOT_PRESENT;
    return callback ? callback(queue,binding.device,binding.family,info,present) : present(queue,info);
}

VKAPI_ATTR VkResult VKAPI_CALL setLatencySleepMode(VkDevice device,VkSwapchainKHR swapchain,const VkLatencySleepModeInfoNV* info) {
    PFN_vkSetLatencySleepModeNV next{};
    {
        std::lock_guard lock(guard);
        const auto item=devices.find(device);
        if (item!=devices.end()) next=item->second.setLatencySleepMode;
    }
    if (!next) return VK_ERROR_EXTENSION_NOT_PRESENT;
    const auto result=next(device,swapchain,info);
    if (result==VK_SUCCESS) {
        std::lock_guard lock(guard);
        const auto item=devices.find(device);
        if (item!=devices.end()) {
            auto& reflex=item->second.reflex;
            reflex.modeObserved=true;
            reflex.enabled=info && info->lowLatencyMode;
            reflex.boost=info && info->lowLatencyBoost;
        }
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL latencySleep(VkDevice device,VkSwapchainKHR swapchain,const VkLatencySleepInfoNV* info) {
    PFN_vkLatencySleepNV next{};
    {
        std::lock_guard lock(guard);
        const auto item=devices.find(device);
        if (item!=devices.end()) next=item->second.latencySleep;
    }
    if (!next) return VK_ERROR_EXTENSION_NOT_PRESENT;
    const auto result=next(device,swapchain,info);
    if (result==VK_SUCCESS) {
        std::lock_guard lock(guard);
        const auto item=devices.find(device);
        if (item!=devices.end()) ++item->second.reflex.sleeps;
    }
    return result;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL instanceProc(VkInstance instance,const char* name) {
    if (!strcmp(name,"vkGetInstanceProcAddr")) return reinterpret_cast<PFN_vkVoidFunction>(&instanceProc);
    if (!strcmp(name,"vkGetDeviceProcAddr")) return reinterpret_cast<PFN_vkVoidFunction>(&deviceProc);
    if (!strcmp(name,"vkCreateInstance")) return reinterpret_cast<PFN_vkVoidFunction>(&createInstance);
    if (!strcmp(name,"vkDestroyInstance")) return reinterpret_cast<PFN_vkVoidFunction>(&destroyInstance);
    if (!strcmp(name,"vkCreateDevice")) return reinterpret_cast<PFN_vkVoidFunction>(&createDevice);
    if (!strcmp(name,"vkDestroyDevice")) return reinterpret_cast<PFN_vkVoidFunction>(&destroyDevice);
    if (!strcmp(name,"vkGetDeviceQueue")) return reinterpret_cast<PFN_vkVoidFunction>(&getDeviceQueue);
    if (!strcmp(name,"vkGetDeviceQueue2")) return reinterpret_cast<PFN_vkVoidFunction>(&getDeviceQueue2);
    if (!strcmp(name,"vkQueuePresentKHR")) return reinterpret_cast<PFN_vkVoidFunction>(&queuePresent);
    if (!instance) return nullptr;
    PFN_vkGetInstanceProcAddr next{};
    {
        std::lock_guard lock(guard);
        const auto item = instances.find(key(instance));
        if (item != instances.end()) next = item->second.next;
    }
    const auto downstream=next ? next(instance,name) : nullptr;
    if (downstream && !strcmp(name,"vkSetLatencySleepModeNV"))
        return reinterpret_cast<PFN_vkVoidFunction>(&setLatencySleepMode);
    if (downstream && !strcmp(name,"vkLatencySleepNV"))
        return reinterpret_cast<PFN_vkVoidFunction>(&latencySleep);
    return downstream;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL deviceProc(VkDevice device,const char* name) {
    if (!strcmp(name,"vkGetDeviceProcAddr")) return reinterpret_cast<PFN_vkVoidFunction>(&deviceProc);
    if (!strcmp(name,"vkDestroyDevice")) return reinterpret_cast<PFN_vkVoidFunction>(&destroyDevice);
    if (!strcmp(name,"vkGetDeviceQueue")) return reinterpret_cast<PFN_vkVoidFunction>(&getDeviceQueue);
    if (!strcmp(name,"vkGetDeviceQueue2")) return reinterpret_cast<PFN_vkVoidFunction>(&getDeviceQueue2);
    if (!strcmp(name,"vkQueuePresentKHR")) return reinterpret_cast<PFN_vkVoidFunction>(&queuePresent);
    PFN_vkGetDeviceProcAddr next{};
    {
        std::lock_guard lock(guard);
        const auto item = devices.find(device);
        if (item != devices.end()) {
            if (!strcmp(name,"vkSetLatencySleepModeNV"))
                return item->second.setLatencySleepMode ? reinterpret_cast<PFN_vkVoidFunction>(&setLatencySleepMode) : nullptr;
            if (!strcmp(name,"vkLatencySleepNV"))
                return item->second.latencySleep ? reinterpret_cast<PFN_vkVoidFunction>(&latencySleep) : nullptr;
            next = item->second.binding.deviceProc;
        }
    }
    return next ? next(device,name) : nullptr;
}
}

extern "C" __declspec(dllexport) VKAPI_ATTR VkResult VKAPI_CALL frameWarpNegotiate(VkNegotiateLayerInterface* requested) {
    if (!requested || requested->loaderLayerInterfaceVersion < 2) return VK_ERROR_INITIALIZATION_FAILED;
    requested->loaderLayerInterfaceVersion = 2;
    requested->pfnGetInstanceProcAddr = instanceProc;
    requested->pfnGetDeviceProcAddr = deviceProc;
    requested->pfnGetPhysicalDeviceProcAddr = nullptr;
    return VK_SUCCESS;
}
extern "C" __declspec(dllexport) bool FrameWarpGetDeviceInfo(VkDevice device,FrameWarpDeviceInfo* out) {
    std::lock_guard lock(guard);
    const auto item = devices.find(device);
    if (!out || item == devices.end()) return false;
    *out = item->second.binding;
    return true;
}

extern "C" __declspec(dllexport) void FrameWarpSetPresentObserver(PresentObserver callback) {
    std::lock_guard lock(guard);
    presentObserver = callback;
}

extern "C" __declspec(dllexport) bool FrameWarpGetReflexInfo(VkDevice device,FrameWarpReflexInfo* out) {
    std::lock_guard lock(guard);
    const auto item=devices.find(device);
    if (!out || item==devices.end()) return false;
    *out=item->second.reflex;
    return true;
}
