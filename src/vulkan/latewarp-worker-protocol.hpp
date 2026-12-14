#pragma once

#include <cstdint>

namespace latewarp_worker {

constexpr uint32_t protocolVersion = 5;
enum class Texture : uint32_t { scene, backbuffer, ui, depth, output, count };
enum class State : uint32_t { starting, ready, submitted, failed };

struct TextureHandle {
    uintptr_t handle{};
    uint32_t width{};
    uint32_t height{};
    uint32_t memoryType{};
};

struct Exchange {
    uint32_t version{protocolVersion};
    uint32_t parentProcessId{};
    uint8_t adapterUuid[16]{};
    State state{State::starting};
    uint32_t status{};
    uintptr_t request{};
    uintptr_t response{};
    uintptr_t stop{};
    uintptr_t inputReady{};
    uintptr_t outputReady{};
    TextureHandle texture[static_cast<uint32_t>(Texture::count)]{};
    wchar_t corePath[2048]{};
    wchar_t logPath[2048]{};
    uint32_t inspectPixels{};
    uint32_t gpuTiming{};
    uint32_t lastGpuMicroseconds{};
    uint32_t lateMouseInput{};
    uint32_t relativeMouseReports{},absoluteMouseReports{};
    alignas(uint64_t) uint64_t lateMouseCounts{};
    float sourceView[16]{};
    float targetView[16]{};
    float sourceProjection[16]{};
    float targetProjection[16]{};
    float jitterX{};
    float jitterY{};
    uint32_t invertedDepth{};
    char error[256]{};
};

}
