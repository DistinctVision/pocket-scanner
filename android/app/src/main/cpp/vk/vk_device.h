#pragma once

#ifndef VK_USE_PLATFORM_ANDROID_KHR
#define VK_USE_PLATFORM_ANDROID_KHR 1
#endif
#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>

/// Explicitly managed Vulkan allocation. The optional mapped pointer stays valid until
/// VkCore::destroy() unmaps the memory.
struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

/// Image, memory and view with the last layout tracked by the command recorder.
struct GpuImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
};

/// Compute pipeline and single descriptor set owned together with their layouts and pool.
struct ComputeKernel {
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
};

/// Descriptor binding number and type for the kernel's set zero.
struct Binding {
    uint32_t binding = 0;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
};

/// Device, command pool and combined graphics and compute queue shared by preview, meshing and
/// training. Serialize queue access on the preview thread and destroy child resources before
/// shutdown().
struct VkCore {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memProps{};

    /// Selects a device with a graphics and compute queue and creates the resettable command pool.
    bool init();
    /// Waits for the device to become idle before releasing the pool, device and instance.
    void shutdown();
    /// Returns the first allowed memory type with all required properties, or UINT32_MAX.
    uint32_t memoryType(uint32_t typeBits, VkMemoryPropertyFlags required) const;
    /// Creates a caller-owned module from SPIR-V words. The code length is in bytes.
    VkShaderModule shaderModule(const uint32_t* words, size_t bytes) const;

    /// Allocates and binds a buffer. Host-visible requests are mapped for the allocation lifetime.
    bool buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags memory, Buffer& out) const;
    /// Unmaps and releases the buffer and its memory after GPU use has finished.
    void destroy(Buffer& buffer) const;
    /// Creates a device image and view for the requested extent, format and usage flags.
    bool image(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage, GpuImage& out) const;
    /// Releases the image view before the image and its backing memory.
    void destroy(GpuImage& image) const;
    /// Builds a compute pipeline from SPIR-V, a binding table and a push constant size in bytes.
    bool compute(const uint32_t* words, size_t bytes, const Binding* bindings, uint32_t bindingCount,
                 uint32_t pushBytes, ComputeKernel& out) const;
    /// Releases the descriptor pool, pipeline and layouts belonging to a kernel.
    void destroy(ComputeKernel& kernel) const;
};
