#pragma once

#include <windows.h>
#include <atomic>
#include <cstdint>

namespace raw_mouse_motion {

struct Delta { int32_t x{},y{}; };

class Decoder {
    std::atomic<uint64_t> absoluteAnchor{};

public:
    Delta displacement(const RAWMOUSE& mouse) {
        if (!(mouse.usFlags&MOUSE_MOVE_ABSOLUTE)) {
            if (mouse.lLastX || mouse.lLastY) absoluteAnchor.store(0,std::memory_order_relaxed);
            return {mouse.lLastX,mouse.lLastY};
        }
        if (mouse.lLastX<0 || mouse.lLastX>65535 || mouse.lLastY<0 || mouse.lLastY>65535)
            return {};
        const bool desktop=(mouse.usFlags&MOUSE_VIRTUAL_DESKTOP)!=0;
        const auto now=uint64_t{1}<<32 | uint64_t(desktop)<<33 | uint64_t(mouse.lLastY)<<16 | uint32_t(mouse.lLastX);
        const auto previous=absoluteAnchor.exchange(now,std::memory_order_relaxed);
        if (!previous || ((previous^now)&(uint64_t{1}<<33))) return {};
        const auto width=GetSystemMetrics(desktop ? SM_CXVIRTUALSCREEN : SM_CXSCREEN);
        const auto height=GetSystemMetrics(desktop ? SM_CYVIRTUALSCREEN : SM_CYSCREEN);
        const auto pixel=[](uint16_t axis,int size) { return int32_t((int64_t(axis)*size+32767)/65535); };
        return {pixel(uint16_t(now),width)-pixel(uint16_t(previous),width),
                pixel(uint16_t(now>>16),height)-pixel(uint16_t(previous>>16),height)};
    }
};

}
