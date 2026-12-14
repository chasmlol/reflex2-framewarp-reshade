#pragma once

#include <windows.h>
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>
#include <stdexcept>
#include <string>

namespace external_image {

inline void check(VkResult status, const char* operation) {
    if (status != VK_SUCCESS)
        throw std::runtime_error(std::string(operation) + " returned " + std::to_string(status));
}

template <typename Function>
Function deviceFunction(VkDevice device, const char* name) {
    auto function = reinterpret_cast<Function>(vkGetDeviceProcAddr(device, name));
    if (!function)
        throw std::runtime_error(std::string("Vulkan device function not available: ") + name);
    return function;
}

inline uint32_t findMemoryType(VkPhysicalDevice adapter, uint32_t mask, VkMemoryPropertyFlags required,
    const VkPhysicalDeviceMemoryProperties* supplied = nullptr) {
    VkPhysicalDeviceMemoryProperties properties{};
    if (supplied) properties = *supplied;
    else vkGetPhysicalDeviceMemoryProperties(adapter, &properties);
    for (uint32_t index = 0; index < properties.memoryTypeCount; ++index) {
        if ((mask & (1u << index)) && (properties.memoryTypes[index].propertyFlags & required) == required)
            return index;
    }
    throw std::runtime_error("No compatible Vulkan memory type");
}

struct Image {
    static constexpr auto handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    VkDevice device{};
    VkImage image{};
    VkDeviceMemory memory{};
    uint32_t memoryType{};

    Image() = default;
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
    ~Image() {
        if (image) vkDestroyImage(device, image, nullptr);
        if (memory) vkFreeMemory(device, memory, nullptr);
    }

    void open(VkPhysicalDevice adapter, VkDevice target, VkFormat format, VkExtent2D extent,
              VkImageUsageFlags usage, HANDLE imported = nullptr, uint32_t importedMemoryType = 0,
              PFN_vkGetPhysicalDeviceImageFormatProperties2 query = vkGetPhysicalDeviceImageFormatProperties2,
              const VkPhysicalDeviceMemoryProperties* memoryProperties = nullptr) {
        device = target;
        VkPhysicalDeviceExternalImageFormatInfo externalFormat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO};
        externalFormat.handleType = handleType;
        VkPhysicalDeviceImageFormatInfo2 request{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, &externalFormat};
        request.format = format;
        request.type = VK_IMAGE_TYPE_2D;
        request.tiling = VK_IMAGE_TILING_OPTIMAL;
        request.usage = usage;
        VkExternalImageFormatProperties externalProperties{VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES};
        VkImageFormatProperties2 supported{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, &externalProperties};
        check(query(adapter, &request, &supported), "external image format query");
        const auto flags = externalProperties.externalMemoryProperties.externalMemoryFeatures;
        if (!(flags & (imported ? VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT : VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT)))
            throw std::runtime_error("The chosen Vulkan image format cannot be shared");

        VkExternalMemoryImageCreateInfo externalImage{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
        externalImage.handleTypes = handleType;
        VkImageCreateInfo description{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &externalImage};
        description.imageType = VK_IMAGE_TYPE_2D;
        description.format = format;
        description.extent = {extent.width, extent.height, 1};
        description.mipLevels = 1;
        description.arrayLayers = 1;
        description.samples = VK_SAMPLE_COUNT_1_BIT;
        description.tiling = VK_IMAGE_TILING_OPTIMAL;
        description.usage = usage;
        description.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        check(vkCreateImage(device, &description, nullptr, &image), "create shared image");
        VkMemoryRequirements requirements{};
        vkGetImageMemoryRequirements(device, image, &requirements);

        VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        dedicated.image = image;
        VkExportMemoryAllocateInfo exportMemory{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, &dedicated};
        exportMemory.handleTypes = handleType;
        VkImportMemoryWin32HandleInfoKHR importMemory{VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR, &dedicated};
        importMemory.handleType = handleType;
        importMemory.handle = imported;
        if (imported) {
            if (importedMemoryType >= VK_MAX_MEMORY_TYPES || !(requirements.memoryTypeBits & (1u << importedMemoryType)))
                throw std::runtime_error("The imported image has an incompatible memory type");
            memoryType = importedMemoryType;
        } else {
            memoryType = findMemoryType(adapter, requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,memoryProperties);
        }
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.pNext = imported ? static_cast<const void*>(&importMemory) : static_cast<const void*>(&exportMemory);
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = memoryType;
        check(vkAllocateMemory(device, &allocation, nullptr, &memory), "allocate shared image memory");
        check(vkBindImageMemory(device, image, memory, 0), "bind shared image memory");
    }

    HANDLE exportHandle() const {
        const auto getHandle = deviceFunction<PFN_vkGetMemoryWin32HandleKHR>(device, "vkGetMemoryWin32HandleKHR");
        VkMemoryGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
        info.memory = memory;
        info.handleType = handleType;
        HANDLE handle{};
        check(getHandle(device, &info, &handle), "export shared image memory");
        return handle;
    }
};

struct Semaphore {
    static constexpr auto handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    VkDevice device{};
    VkSemaphore semaphore{};

    Semaphore() = default;
    Semaphore(const Semaphore&) = delete;
    Semaphore& operator=(const Semaphore&) = delete;
    ~Semaphore() { if (semaphore) vkDestroySemaphore(device, semaphore, nullptr); }

    void open(VkDevice target, HANDLE imported = nullptr) {
        device = target;
        VkExportSemaphoreCreateInfo exportInfo{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        exportInfo.handleTypes = handleType;
        VkSemaphoreCreateInfo createInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        createInfo.pNext = imported ? nullptr : &exportInfo;
        check(vkCreateSemaphore(device, &createInfo, nullptr, &semaphore), "create shared semaphore");
        if (!imported) return;
        const auto import = deviceFunction<PFN_vkImportSemaphoreWin32HandleKHR>(device, "vkImportSemaphoreWin32HandleKHR");
        VkImportSemaphoreWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR};
        info.semaphore = semaphore;
        info.handleType = handleType;
        info.handle = imported;
        check(import(device, &info), "import shared semaphore");
    }

    HANDLE exportHandle() const {
        const auto getHandle = deviceFunction<PFN_vkGetSemaphoreWin32HandleKHR>(device, "vkGetSemaphoreWin32HandleKHR");
        VkSemaphoreGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR};
        info.semaphore = semaphore;
        info.handleType = handleType;
        HANDLE handle{};
        check(getHandle(device, &info, &handle), "export shared semaphore");
        return handle;
    }
};

inline void transferOwnership(VkCommandBuffer cmd, VkImage image, uint32_t from, uint32_t to,
                              VkAccessFlags src, VkAccessFlags dst, VkImageLayout oldLayout = VK_IMAGE_LAYOUT_GENERAL) {
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = src;
    barrier.dstAccessMask = dst;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.srcQueueFamilyIndex = from;
    barrier.dstQueueFamilyIndex = to;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, src ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         dst ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
}

}
