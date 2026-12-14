#define ImTextureID ImU64
#include <imgui.h>
#include <reshade.hpp>
#include <sl.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <process.h>
#include <MinHook.h>
#include "game-worker.hpp"
#include "game-mouse.hpp"

namespace {
PFun_slSetConstants* originalConstants{};
PFun_slSetTag* originalTags{};
PFun_slSetTagForFrame* originalFrameTags{};
std::once_flag installOnce;
std::atomic_uint constantCalls{0}, tagCalls{0}, presentCalls{0};
std::atomic_bool overlayOpen{};
std::atomic_uint taggedTypes[128]{};
std::mutex captureMutex, backendMutex;
sl::Constants camera;
sl::Constants previousCamera;
uint32_t cameraId{}, taggedId{};
struct TaggedResources { sl::Resource color{}, depth{}, ui{}; };
TaggedResources tagsForFrame;
enum class BackendStatus { idle, initializing, ready, failed };
std::atomic<BackendStatus> backendStatus{BackendStatus::idle};
HANDLE backendInitThread{};
reshade::api::swapchain* activeChain{};
bool workerNoFg{};
bool followMouse{};
game_mouse::Aim mouseAim;
latewarp_worker::Exchange* mouseExchange{};
uint32_t inspectOrdinal{};
std::unique_ptr<game_worker::Capture> workerCapture;
VkDevice workerDevice{};
std::atomic_bool running{};
bool previouslyPressed{};
wchar_t trigger[MAX_PATH]{};
game_worker::PresentFeedback presentFeedback;
struct PresentContext {
    VkQueue queue{};
    VkSwapchainKHR swapchain{};
    uint32_t index{};
    reshade::api::resource image{};
    VkExtent2D extent{};
    bool valid{};
};
thread_local PresentContext pending;
struct MeteredBatch {
    uint32_t ordinal{}, size{}, frameId{};
    sl::Constants previous, current;
    bool cameraValid{};
};
MeteredBatch batch;
SetPresentObserver setPresentObserver{};

void log(const char* message) {
    reshade::log::message(reshade::log::level::info, message);
}

void setRunning(bool enabled) {
    if (running.exchange(enabled)!=enabled)
        log(enabled ? "[Vulkan Frame Warp] enabled" : "[Vulkan Frame Warp] disabled");
}

FrameWarpReflexInfo gameReflexInfo(reshade::api::device* device) {
    static const auto getInfo=[] {
        const auto bridge=GetModuleHandleW(L"FrameWarpDeviceBridge.dll");
        return bridge ? reinterpret_cast<GetFrameWarpReflexInfo>(GetProcAddress(bridge,"FrameWarpGetReflexInfo")) : nullptr;
    }();
    FrameWarpReflexInfo info{};
    if (getInfo && device->get_api()==reshade::api::device_api::vulkan)
        getInfo(reinterpret_cast<VkDevice>(device->get_native()),&info);
    return info;
}

void drawSettings(reshade::api::effect_runtime* runtime) {
    bool enabled=running.load(std::memory_order_relaxed);
    if (ImGui::Checkbox("Enable Frame Warp", &enabled)) setRunning(enabled);
    ImGui::SameLine();
    ImGui::TextDisabled("F10");

    const char* status="Waiting for DLSS Frame Generation inputs";
    switch (backendStatus.load(std::memory_order_acquire)) {
    case BackendStatus::idle: break;
    case BackendStatus::initializing: status="Starting NVIDIA Latewarp"; break;
    case BackendStatus::ready: status="Ready"; break;
    case BackendStatus::failed: status="NVIDIA Latewarp could not start"; break;
    }
    if (presentFeedback.failed.load(std::memory_order_relaxed)) status="Warp paused after a worker error";
    if (!enabled) status="Disabled";
    ImGui::Text("Status: %s", status);

    const auto warped=presentFeedback.warped.load(std::memory_order_relaxed);
    const auto generated=presentFeedback.generated.load(std::memory_order_relaxed);
    const auto skipped=presentFeedback.busy.load(std::memory_order_relaxed);
    ImGui::Text("Warped presents: %llu (%llu generated)", static_cast<unsigned long long>(warped),
        static_cast<unsigned long long>(generated));
    ImGui::Text("Original image used when busy: %llu", static_cast<unsigned long long>(skipped));
    const auto multiplier=presentFeedback.lastBatchSize.load(std::memory_order_relaxed);
    if (multiplier>1) ImGui::Text("Last measured DLSS multiplier: %ux", multiplier);

    const auto lastWarp=presentFeedback.lastWarpMs.load(std::memory_order_relaxed);
    if (lastWarp) ImGui::Text("Last warped present: %.1f s ago", double(GetTickCount64()-lastWarp)/1000.0);
    const auto reflex=gameReflexInfo(runtime->get_device());
    if (reflex.modeObserved)
        ImGui::Text("Game Reflex: %s", reflex.enabled ? (reflex.boost ? "On + Boost" : "On") : "Off");
    else
        ImGui::TextDisabled("Game Reflex: controlled by the game");
    ImGui::TextWrapped("Close ReShade, turn the camera in gameplay, then reopen this panel. "
        "Frame Warp pauses while ReShade is open.");
}

bool onOverlay(reshade::api::effect_runtime*,bool open,reshade::api::input_source) {
    overlayOpen.store(open,std::memory_order_relaxed);
    return false;
}

struct WorkerStart {
    VkDevice device;
    VkQueue queue;
    uint32_t family;
    VkExtent2D extent, depth;
};

unsigned __stdcall initializeWorker(void* context) {
    const std::unique_ptr<WorkerStart> start(static_cast<WorkerStart*>(context));
    auto status=BackendStatus::failed;
    try {
        workerCapture=std::make_unique<game_worker::Capture>();
        workerCapture->initialize(start->device,start->queue,start->family,start->extent,start->depth,followMouse);
        if (followMouse) {
            std::lock_guard capture(captureMutex);
            mouseExchange=workerCapture->mouseExchange();
            log(mouseExchange ? "[Vulkan Frame Warp] independent late mouse input ready"
                : "[Vulkan Frame Warp] independent mouse registration unavailable, using game reports");
        }
        status=BackendStatus::ready;
        log("[Vulkan Frame Warp] game textures connected to GPU worker");
    } catch (const std::exception& error) {
        log(error.what());
    }
    backendStatus.store(status,std::memory_order_release);
    return 0;
}

void stopWorker() {
    if (backendInitThread) {
        WaitForSingleObject(backendInitThread,INFINITE);
        CloseHandle(backendInitThread);
        backendInitThread=nullptr;
    }
    {
        std::lock_guard capture(captureMutex);
        mouseExchange=nullptr;
        mouseAim.validShared=false;
    }
    workerCapture.reset();
    presentFeedback.failed.store(false,std::memory_order_relaxed);
    workerDevice=nullptr;
    batch={};
    backendStatus.store(BackendStatus::idle,std::memory_order_release);
}

sl::Result onConstants(const sl::Constants& c, const sl::FrameToken& frame, const sl::ViewportHandle& view) {
    const auto id = static_cast<uint32_t>(frame);
    {
        std::lock_guard lock(captureMutex);
        if (cameraId!=id) {
            previousCamera=camera;
            if (followMouse) mouseAim.update(camera,c,mouseExchange);
        }
        camera = c;
        cameraId = id;
    }
    const auto count = ++constantCalls;
    if (count <= 12 || count % 300 == 0) {
        char line[512];
        snprintf(line, sizeof line,
            "[Vulkan Frame Warp] constants #%u frame=%u view=%u fov=%g depthInverted=%u forward=(%g,%g,%g) jitter=(%g,%g)",
            count, static_cast<unsigned>(frame), static_cast<unsigned>(view), c.cameraFOV,
            static_cast<unsigned>(c.depthInverted), c.cameraFwd.x, c.cameraFwd.y, c.cameraFwd.z, c.jitterOffset.x, c.jitterOffset.y);
        log(line);
        if (followMouse && count%300==0) {
            std::lock_guard lock(captureMutex);
            LONG workerRelative{},workerAbsolute{};
            if (mouseExchange) {
                workerRelative=InterlockedCompareExchange(reinterpret_cast<LONG volatile*>(&mouseExchange->relativeMouseReports),0,0);
                workerAbsolute=InterlockedCompareExchange(reinterpret_cast<LONG volatile*>(&mouseExchange->absoluteMouseReports),0,0);
            }
            snprintf(line,sizeof line,"[Vulkan Frame Warp] mouse reports game relative=%u absolute=%u worker relative=%ld absolute=%ld, fit x=%u %.3f y=%u %.3f",
                game_mouse::relativeReports.load(),game_mouse::absoluteReports.load(),workerRelative,workerAbsolute,
                mouseAim.yaw.samples,mouseAim.yaw.agreement(),mouseAim.pitch.samples,mouseAim.pitch.agreement());
            log(line);
        }
    }
    return originalConstants(c,frame,view);
}

void noteTags(const sl::ResourceTag* tags, uint32_t count, sl::CommandBuffer* cmd, uint32_t frame = 0) {
    ++tagCalls;
    {
        std::lock_guard lock(captureMutex);
        const auto id = frame ? frame : cameraId;
        if (taggedId != id) {
            tagsForFrame = {};
            taggedId = id;
        }
        for (uint32_t i = 0; tags && i < count; ++i) {
            const auto& tag = tags[i];
            if (!tag.resource || !tag.resource->native || !tag.resource->view
                || tag.lifecycle != sl::eValidUntilPresent) continue;
            switch (tag.type) {
                case sl::kBufferTypeDepth: tagsForFrame.depth = *tag.resource; break;
                case sl::kBufferTypeHUDLessColor: tagsForFrame.color = *tag.resource; break;
                case sl::kBufferTypeUIColorAndAlpha: tagsForFrame.ui = *tag.resource; break;
            }
        }
    }
    for (uint32_t i = 0; tags && i < count; ++i) {
        const auto& tag = tags[i];
        const auto* r = tag.resource;
        if (!r || !r->native || tag.type >= 128 || ++taggedTypes[tag.type] > 4) continue;
        char line[512];
        snprintf(line, sizeof line,
            "[Vulkan Frame Warp] tag=%u lifetime=%u cmd=%p native=%p view=%p fmt=%u layout=%u usage=%#x dims=%ux%u rect=%ux%u",
            tag.type, tag.lifecycle, cmd, r->native, r->view, r->nativeFormat, r->state, r->usage,
            r->width, r->height, tag.extent.width, tag.extent.height);
        log(line);
    }
}

sl::Result onTags(const sl::ViewportHandle& view, const sl::ResourceTag* tags, uint32_t count, sl::CommandBuffer* cmd) {
    noteTags(tags, count, cmd);
    return originalTags(view,tags,count,cmd);
}

sl::Result onFrameTags(const sl::FrameToken& frame, const sl::ViewportHandle& view,
    const sl::ResourceTag* tags, uint32_t count, sl::CommandBuffer* cmd) {
    noteTags(tags, count, cmd);
    return originalFrameTags(frame,view,tags,count,cmd);
}

template <typename Function>
void install(HMODULE streamline,const char* name,Function* callback,Function*& original) {
    auto* entry=reinterpret_cast<void*>(GetProcAddress(streamline,name));
    if (!entry) return;
    void* trampoline{};
    auto result=MH_CreateHook(entry,reinterpret_cast<void*>(callback),&trampoline);
    if (result==MH_OK) {
        original=reinterpret_cast<Function*>(trampoline);
        result=MH_QueueEnableHook(entry);
    }
    char line[232];
    snprintf(line,sizeof line,"[Vulkan Frame Warp] %s hook: %s",name,MH_StatusToString(result));
    log(line);
}

void tryInstall() {
    const HMODULE sl = GetModuleHandleW(L"sl.interposer.dll");
    if (!sl) return;
    std::call_once(installOnce, [sl] {
        HMODULE pinned = nullptr;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                reinterpret_cast<LPCWSTR>(&tryInstall), &pinned)) return;
        if (followMouse) log(game_mouse::install() ? "[Vulkan Frame Warp] observing game mouse reports"
            : "[Vulkan Frame Warp] game mouse input endpoint unavailable");
        if (MH_Initialize()!=MH_OK) {
            log("[Vulkan Frame Warp] could not initialize Streamline hooks");
            return;
        }
        install(sl,"slSetConstants",&onConstants,originalConstants);
        install(sl,"slSetTag",&onTags,originalTags);
        install(sl,"slSetTagForFrame",&onFrameTags,originalFrameTags);
        if (MH_ApplyQueued()!=MH_OK) log("[Vulkan Frame Warp] could not activate Streamline hooks");
    });
}

sl::Constants interpolate(const sl::Constants& previous,const sl::Constants& current,float fraction) {
    auto result=current;
    if (previous.cameraFOV!=current.cameraFOV || previous.cameraAspectRatio!=current.cameraAspectRatio)
        return result;
    const auto load=[](const sl::float3& a) { return DirectX::XMVectorSet(a.x,a.y,a.z,0); };
    const auto blend=[&](const sl::float3& a,const sl::float3& b) {
        return DirectX::XMVector3Normalize(DirectX::XMVectorLerp(load(a),load(b),fraction));
    };
    const auto forward=blend(previous.cameraFwd,current.cameraFwd);
    const auto rawRight=blend(previous.cameraRight,current.cameraRight);
    if (DirectX::XMVectorGetX(DirectX::XMVector3Dot(load(previous.cameraFwd),load(current.cameraFwd)))<0.95f)
        return result;
    const auto right=DirectX::XMVector3Normalize(DirectX::XMVectorSubtract(rawRight,
        DirectX::XMVectorMultiply(forward,DirectX::XMVector3Dot(forward,rawRight))));
    auto up=DirectX::XMVector3Cross(forward,right);
    if (DirectX::XMVectorGetX(DirectX::XMVector3Dot(up,load(current.cameraUp)))<0)
        up=DirectX::XMVectorNegate(up);
    const auto copy=[](DirectX::FXMVECTOR v) {
        return sl::float3{DirectX::XMVectorGetX(v),DirectX::XMVectorGetY(v),DirectX::XMVectorGetZ(v)};
    };
    result.cameraFwd=copy(forward);
    result.cameraRight=copy(right);
    result.cameraUp=copy(up);
    return result;
}

VkResult nativePresent(VkQueue queue, VkDevice device, uint32_t family,
                       const VkPresentInfoKHR* info, PFN_vkQueuePresentKHR next) {
    const auto frame = pending;
    pending.valid = false;
    if (!frame.valid || frame.queue != queue || info->swapchainCount != 1
        || info->pSwapchains[0] != frame.swapchain || info->pImageIndices[0] != frame.index)
        return next(queue,info);
    std::lock_guard lock(backendMutex);
    sl::Constants current, previous;
    uint32_t frameId=0;
    game_mouse::Angles aim{0.035f,0.f};
    TaggedResources inputs;
    {
        std::lock_guard capture(captureMutex);
        if (cameraId == taggedId) { current = camera; previous = previousCamera; frameId=cameraId; inputs = tagsForFrame; }
        if (followMouse) aim=mouseAim.late(mouseExchange);
    }
    const bool hasInputs=inputs.depth.native && (workerNoFg || (inputs.color.native && inputs.ui.native));
    {
        uint32_t batchSize=0;
        for (auto* item=static_cast<const VkBaseInStructure*>(info->pNext);item;item=item->pNext) {
            if (item->sType==VK_STRUCTURE_TYPE_SET_PRESENT_CONFIG_NV)
                batchSize=reinterpret_cast<const VkSetPresentConfigNV*>(item)->numFramesPerBatch;
        }
        if (batchSize) {
            batch={1,batchSize,frameId,previous,current,hasInputs};
        } else if (batch.ordinal && batch.ordinal<batch.size) {
            ++batch.ordinal;
        } else {
            batch={};
        }
        if (!hasInputs) return next(queue,info);
        if (!workerNoFg && (inputs.color.width != frame.extent.width || inputs.color.height != frame.extent.height
            || inputs.ui.width != frame.extent.width || inputs.ui.height != frame.extent.height
            || inputs.color.nativeFormat != VK_FORMAT_R8G8B8A8_UNORM || inputs.ui.nativeFormat != VK_FORMAT_R8G8B8A8_UNORM))
            return next(queue,info);
        if (inputs.depth.nativeFormat != VK_FORMAT_D24_UNORM_S8_UINT) return next(queue,info);
        const auto status=backendStatus.load(std::memory_order_acquire);
        if (status==BackendStatus::idle) {
            auto start=std::make_unique<WorkerStart>(WorkerStart{device,queue,family,frame.extent,
                {inputs.depth.width,inputs.depth.height}});
            backendStatus.store(BackendStatus::initializing,std::memory_order_release);
            workerDevice=device;
            backendInitThread=reinterpret_cast<HANDLE>(_beginthreadex(nullptr,0,initializeWorker,start.get(),0,nullptr));
            if (backendInitThread) start.release();
            else backendStatus.store(BackendStatus::failed,std::memory_order_release);
        }
        if (status!=BackendStatus::ready) return next(queue,info);
        if (followMouse && std::abs(aim.yaw)+std::abs(aim.pitch)<0.0002f) return next(queue,info);
        if (inspectOrdinal && (inspectOrdinal!=batch.ordinal || batch.ordinal>=batch.size)) return next(queue,info);
        if (batch.ordinal && !batch.cameraValid) return next(queue,info);
        if (batch.ordinal && batch.ordinal<batch.size)
            current=interpolate(batch.previous,batch.current,float(batch.ordinal)/float(batch.size));
        else if (batch.ordinal)
            current=batch.current;
        return workerCapture->present(queue,info,next,reinterpret_cast<VkImage>(frame.image.handle),
            frame.extent,current,inputs.color,inputs.depth,inputs.ui,batch.ordinal,batch.size,
            batch.ordinal ? batch.frameId : frameId,aim.yaw,aim.pitch,presentFeedback);
    }
}

void onDevice(reshade::api::device* device) {
    if (device->get_api() != reshade::api::device_api::vulkan) return;
    tryInstall();
    const HMODULE bridge=GetModuleHandleW(L"FrameWarpDeviceBridge.dll");
    if (bridge) setPresentObserver=reinterpret_cast<SetPresentObserver>(GetProcAddress(bridge,"FrameWarpSetPresentObserver"));
    if (setPresentObserver) setPresentObserver(&nativePresent);
}

void onDestroyDevice(reshade::api::device* device) {
    if (device->get_api()!=reshade::api::device_api::vulkan) return;
    std::lock_guard lock(backendMutex);
    if (reinterpret_cast<VkDevice>(device->get_native())==workerDevice) stopWorker();
}

void onDestroyChain(reshade::api::swapchain* chain, bool) {
    std::lock_guard lock(backendMutex);
    if (chain == activeChain) {
        stopWorker();
        activeChain = nullptr;
    }
}
void onPresent(reshade::api::command_queue* queue, reshade::api::swapchain* chain,
    const reshade::api::rect*, const reshade::api::rect*, uint32_t, const reshade::api::rect*) {
    if (queue->get_device()->get_api() != reshade::api::device_api::vulkan) return;
    tryInstall();
    {
        std::lock_guard lock(backendMutex);
        DWORD foreground{};
        GetWindowThreadProcessId(GetForegroundWindow(),&foreground);
        const bool pressed = foreground==GetCurrentProcessId() && (GetAsyncKeyState(VK_F10) & 0x8000) != 0;
        if (pressed && !previouslyPressed) {
            setRunning(!running.load(std::memory_order_relaxed));
        }
        previouslyPressed = pressed;
        if (!overlayOpen.load(std::memory_order_relaxed)
            && (!followMouse || foreground==GetCurrentProcessId())
            && (running || (trigger[0] && GetFileAttributesW(trigger) != INVALID_FILE_ATTRIBUTES))) {
            TaggedResources inputs;
            {
                std::lock_guard capture(captureMutex);
                if (cameraId==taggedId) inputs=tagsForFrame;
            }
            const bool hasInputs=inputs.depth.native && (workerNoFg || (inputs.color.native && inputs.ui.native));
            if (hasInputs || activeChain==chain) {
                if (!activeChain) activeChain=chain;
                if (activeChain==chain && setPresentObserver) {
                    const auto back=chain->get_current_back_buffer();
                    const auto desc=queue->get_device()->get_resource_desc(back);
                    if (desc.texture.format == reshade::api::format::b8g8r8a8_typeless
                        || desc.texture.format == reshade::api::format::b8g8r8a8_unorm) {
                        pending = {reinterpret_cast<VkQueue>(queue->get_native()),reinterpret_cast<VkSwapchainKHR>(chain->get_native()),
                            chain->get_current_back_buffer_index(),back,{desc.texture.width,desc.texture.height},true};
                    }
                }
            }
        }
    }

    const auto count = ++presentCalls;
    if (count <= 24 || count % 300 == 0) {
        char line[512];
        snprintf(line, sizeof line,
            "[Vulkan Frame Warp] present #%u queue=%llx chain=%llx slot=%u image=%llx slConstants=%u slTags=%u",
            count, (unsigned long long)queue->get_native(), (unsigned long long)chain->get_native(),
            chain->get_current_back_buffer_index(), (unsigned long long)chain->get_current_back_buffer().handle,
            constantCalls.load(), tagCalls.load());
        log(line);
        if (count%300==0) {
            const auto reflex=gameReflexInfo(queue->get_device());
            if (reflex.modeObserved || reflex.sleeps) {
                snprintf(line,sizeof line,"[Vulkan Frame Warp] game Reflex mode=%s driver sleeps=%llu warped presents=%llu",
                    reflex.modeObserved ? (reflex.enabled ? (reflex.boost ? "on+boost" : "on") : "off") : "unobserved",
                    static_cast<unsigned long long>(reflex.sleeps),
                    static_cast<unsigned long long>(presentFeedback.warped.load(std::memory_order_relaxed)));
                log(line);
            }
        }
    }
}
}

extern "C" __declspec(dllexport) const char* NAME = "Vulkan Frame Warp";
extern "C" __declspec(dllexport) const char* DESCRIPTION = "Applies NVIDIA Latewarp at Vulkan presentation time. F10 toggles Frame Warp.";
BOOL WINAPI DllMain(HINSTANCE module, DWORD reason, LPVOID reserved) {
    if (reason == DLL_PROCESS_ATTACH) {
        if (!GetEnvironmentVariableW(L"LW_WORKER_EXE",nullptr,0)) return FALSE;
        if (!reshade::register_addon(module)) return FALSE;
        GetEnvironmentVariableW(L"LW_GAME_TRIGGER",trigger,MAX_PATH);
        workerNoFg=GetEnvironmentVariableW(L"LW_NO_FG",nullptr,0)>0;
        followMouse=GetEnvironmentVariableW(L"LW_FOLLOW_MOUSE",nullptr,0)>0;
        running=GetEnvironmentVariableW(L"LW_ENABLE_ON_START",nullptr,0)>0;
        wchar_t ordinal[8]{};
        if (GetEnvironmentVariableW(L"LW_INSPECT_ORDINAL",ordinal,static_cast<DWORD>(std::size(ordinal))))
            inspectOrdinal=wcstoul(ordinal,nullptr,10);
        reshade::register_event<reshade::addon_event::init_device>(onDevice);
        reshade::register_event<reshade::addon_event::reshade_open_overlay>(onOverlay);
        reshade::register_event<reshade::addon_event::destroy_device>(onDestroyDevice);
        reshade::register_event<reshade::addon_event::destroy_swapchain>(onDestroyChain);
        reshade::register_event<reshade::addon_event::present>(onPresent);
        reshade::register_overlay(nullptr,drawSettings);
    } else if (reason == DLL_PROCESS_DETACH && !reserved) {
        reshade::unregister_addon(module);
    }
    return TRUE;
}
