#pragma once

#include <vulkan/vk_layer.h>

struct FrameWarpDeviceInfo {
    VkInstance instance;
    VkPhysicalDevice physical;
    PFN_vkGetInstanceProcAddr instanceProc;
    PFN_vkGetDeviceProcAddr deviceProc;
    PFN_vkSetDeviceLoaderData setLoaderData;
};

struct FrameWarpReflexInfo {
    uint64_t sleeps{};
    bool modeObserved{};
    bool enabled{};
    bool boost{};
};

using PresentObserver = VkResult (*)(VkQueue,VkDevice,uint32_t,const VkPresentInfoKHR*,PFN_vkQueuePresentKHR);
using SetPresentObserver = void (*)(PresentObserver);
using GetFrameWarpDeviceInfo = bool (*)(VkDevice,FrameWarpDeviceInfo*);
using GetFrameWarpReflexInfo = bool (*)(VkDevice,FrameWarpReflexInfo*);
