#pragma once

#include <windows.h>
#include "latewarp-worker-protocol.hpp"
#include "raw-mouse-motion.hpp"

namespace latewarp_worker {

class MouseSink {
    HANDLE thread{};
    HANDLE started{};
    DWORD threadId{};
    Exchange* exchange{};
    raw_mouse_motion::Decoder decoder;

    static LRESULT CALLBACK onMessage(HWND hwnd,UINT message,WPARAM wParam,LPARAM lParam) {
        if (message==WM_NCCREATE) {
            const auto* create=reinterpret_cast<const CREATESTRUCTW*>(lParam);
            SetWindowLongPtrW(hwnd,GWLP_USERDATA,reinterpret_cast<LONG_PTR>(create->lpCreateParams));
        }
        if (message==WM_INPUT) {
            auto* sink=reinterpret_cast<MouseSink*>(GetWindowLongPtrW(hwnd,GWLP_USERDATA));
            DWORD foreground{};
            GetWindowThreadProcessId(GetForegroundWindow(),&foreground);
            if (sink && foreground==sink->exchange->parentProcessId) {
                auto* state=sink->exchange;
                RAWINPUT packet{};
                UINT bytes=sizeof(packet);
                const auto result=GetRawInputData(reinterpret_cast<HRAWINPUT>(lParam),RID_INPUT,&packet,&bytes,sizeof(RAWINPUTHEADER));
                const auto& mouse=packet.data.mouse;
                if (result>=sizeof(RAWINPUTHEADER)+sizeof(RAWMOUSE) && result!=UINT(-1)
                    && packet.header.dwType==RIM_TYPEMOUSE) {
                    if (mouse.usFlags&MOUSE_MOVE_ABSOLUTE)
                        InterlockedIncrement(reinterpret_cast<LONG volatile*>(&state->absoluteMouseReports));
                    else if (mouse.lLastX || mouse.lLastY)
                        InterlockedIncrement(reinterpret_cast<LONG volatile*>(&state->relativeMouseReports));
                    const auto movement=sink->decoder.displacement(mouse);
                    if (!movement.x && !movement.y) return DefWindowProcW(hwnd,message,wParam,lParam);
                    auto* address=reinterpret_cast<LONG64 volatile*>(&state->lateMouseCounts);
                    const auto old=static_cast<uint64_t>(InterlockedCompareExchange64(address,0,0));
                    const uint32_t x=static_cast<uint32_t>(old)+static_cast<uint32_t>(movement.x);
                    const uint32_t y=static_cast<uint32_t>(old>>32)+static_cast<uint32_t>(movement.y);
                    InterlockedExchange64(address,static_cast<LONG64>(uint64_t(y)<<32|x));
                }
            }
        }
        return DefWindowProcW(hwnd,message,wParam,lParam);
    }

    static DWORD WINAPI run(void* context) {
        auto& self=*static_cast<MouseSink*>(context);
        constexpr wchar_t name[]=L"LatewarpWorkerMouseInput";
        WNDCLASSW window{};
        window.lpfnWndProc=onMessage;
        window.hInstance=GetModuleHandleW(nullptr);
        window.lpszClassName=name;
        if (!RegisterClassW(&window)) {
            SetEvent(self.started);
            return 1;
        }
        const auto hwnd=CreateWindowExW(0,name,L"",0,0,0,0,0,HWND_MESSAGE,nullptr,window.hInstance,&self);
        RAWINPUTDEVICE mouse{1,2,RIDEV_INPUTSINK,hwnd};
        const bool ready=hwnd && RegisterRawInputDevices(&mouse,1,sizeof(mouse));
        if (ready) InterlockedExchange(reinterpret_cast<LONG volatile*>(&self.exchange->lateMouseInput),2);
        SetEvent(self.started);
        if (ready) {
            MSG message{};
            while (GetMessageW(&message,nullptr,0,0)>0) DispatchMessageW(&message);
            mouse.dwFlags=RIDEV_REMOVE;
            mouse.hwndTarget=nullptr;
            RegisterRawInputDevices(&mouse,1,sizeof(mouse));
        }
        if (hwnd) DestroyWindow(hwnd);
        UnregisterClassW(name,window.hInstance);
        return ready ? 0 : 1;
    }

public:
    void start(Exchange& state) {
        if (!state.lateMouseInput) return;
        exchange=&state;
        started=CreateEventW(nullptr,TRUE,FALSE,nullptr);
        if (!started) return;
        thread=CreateThread(nullptr,0,run,this,0,&threadId);
        if (thread) WaitForSingleObject(started,INFINITE);
    }

    ~MouseSink() {
        if (thread) {
            PostThreadMessageW(threadId,WM_QUIT,0,0);
            WaitForSingleObject(thread,INFINITE);
            CloseHandle(thread);
        }
        if (started) CloseHandle(started);
    }
};
}
