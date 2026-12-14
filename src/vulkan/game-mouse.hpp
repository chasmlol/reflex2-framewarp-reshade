#pragma once

#include <Windows.h>
#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <cstring>
#include "raw-mouse-motion.hpp"

namespace game_mouse {

struct Counts {
    uint32_t x{},y{};
};

inline std::atomic<uint64_t> counts{};
inline std::atomic_uint relativeReports{},absoluteReports{};
inline raw_mouse_motion::Decoder decoder;
inline decltype(&GetRawInputData) original{};

inline UINT WINAPI receive(HRAWINPUT input,UINT command,LPVOID data,PUINT bytes,UINT headerSize) {
    const auto result=original(input,command,data,bytes,headerSize);
    if (command!=RID_INPUT || !data || result==UINT(-1) || result<sizeof(RAWINPUTHEADER)+sizeof(RAWMOUSE))
        return result;
    const auto* raw=static_cast<const RAWINPUT*>(data);
    if (raw->header.dwType!=RIM_TYPEMOUSE) return result;
    const auto& mouse=raw->data.mouse;
    if (mouse.usFlags&MOUSE_MOVE_ABSOLUTE) ++absoluteReports;
    else if (mouse.lLastX || mouse.lLastY) ++relativeReports;
    const auto movement=decoder.displacement(mouse);
    if ((!movement.x && !movement.y) || std::abs(int64_t(movement.x))>4096 || std::abs(int64_t(movement.y))>4096)
        return result;
    auto old=counts.load(std::memory_order_relaxed);
    for (;;) {
        const auto x=static_cast<uint32_t>(old)+static_cast<uint32_t>(movement.x);
        const auto y=static_cast<uint32_t>(old>>32)+static_cast<uint32_t>(movement.y);
        if (counts.compare_exchange_weak(old,uint64_t(y)<<32|x,std::memory_order_relaxed)) break;
    }
    return result;
}

inline bool install() {
    auto* base=reinterpret_cast<uint8_t*>(GetModuleHandleW(nullptr));
    const auto* dos=reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (!dos || dos->e_magic!=IMAGE_DOS_SIGNATURE) return false;
    const auto* pe=reinterpret_cast<const IMAGE_NT_HEADERS*>(base+dos->e_lfanew);
    if (pe->Signature!=IMAGE_NT_SIGNATURE) return false;
    const auto imports=pe->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!imports.VirtualAddress) return false;
    for (auto* record=reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base+imports.VirtualAddress);record->Name;++record) {
        if (!record->OriginalFirstThunk) continue;
        auto* entry=reinterpret_cast<IMAGE_THUNK_DATA*>(base+record->FirstThunk);
        const auto* names=reinterpret_cast<const IMAGE_THUNK_DATA*>(base+record->OriginalFirstThunk);
        for (; names->u1.AddressOfData; ++names,++entry) {
            if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal)) continue;
            const auto* named=reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base+names->u1.AddressOfData);
            if (strcmp(reinterpret_cast<const char*>(named->Name),"GetRawInputData")) continue;
            DWORD protection{};
            if (!VirtualProtect(&entry->u1.Function,sizeof(entry->u1.Function),PAGE_READWRITE,&protection))
                return false;
            original=reinterpret_cast<decltype(original)>(entry->u1.Function);
            InterlockedExchangePointer(reinterpret_cast<void* volatile*>(&entry->u1.Function),reinterpret_cast<void*>(&receive));
            DWORD restored{};
            VirtualProtect(&entry->u1.Function,sizeof(entry->u1.Function),protection,&restored);
            return original!=nullptr;
        }
    }
    return false;
}

inline Counts sample() {
    const auto xy=counts.load(std::memory_order_relaxed);
    return {static_cast<uint32_t>(xy),static_cast<uint32_t>(xy>>32)};
}

inline Counts sampleShared(latewarp_worker::Exchange& exchange) {
    const auto xy=static_cast<uint64_t>(InterlockedCompareExchange64(
        reinterpret_cast<LONG64 volatile*>(&exchange.lateMouseCounts),0,0));
    return {static_cast<uint32_t>(xy),static_cast<uint32_t>(xy>>32)};
}

struct Axis {
    double covariance{}, inputSquare{}, angleSquare{};
    unsigned samples{};

    void add(int32_t delta,float angle) {
        if (std::abs(int64_t(delta))<4 || std::abs(int64_t(delta))>1600 || !std::isfinite(angle) || std::abs(angle)>0.65f) return;
        constexpr double decay=.97;
        covariance=decay*covariance+double(delta)*angle;
        inputSquare=decay*inputSquare+double(delta)*delta;
        angleSquare=decay*angleSquare+double(angle)*angle;
        ++samples;
    }

    float predict(int32_t delta) const {
        if (samples<12 || agreement()<0.76) return 0.f;
        const double gain=covariance/inputSquare;
        if (std::abs(gain)<0.00001 || std::abs(gain)>0.02) return 0.f;
        return std::clamp(static_cast<float>(gain*delta),-.10f,.10f);
    }

    double agreement() const {
        return inputSquare>0 && angleSquare>0 ? covariance*covariance/(inputSquare*angleSquare) : 0;
    }
};

struct Angles { float yaw{},pitch{}; };

struct Aim {
    static constexpr uint32_t window=6, testedDelays=4;
    struct Sample {
        Counts counts{};
        float turnX{},turnY{};
    };
    Counts sampled{};
    Counts sampledShared{};
    Axis yaw,pitch;
    bool valid{},validShared{};
    LARGE_INTEGER sampledAt{};
    std::array<Sample,window+testedDelays> history{};
    std::array<Axis,testedDelays> yawFits{},pitchFits{};
    uint32_t updates{};
    float angleX{},angleY{};

    static Axis strongest(const std::array<Axis,testedDelays>& fits) {
        const Axis* best=&fits.front();
        for (const auto& fit:fits)
            if (fit.samples>=12 && (best->samples<12 || fit.agreement()>best->agreement()))
                best=&fit;
        return *best;
    }

    void update(const sl::Constants& previous,const sl::Constants& current,latewarp_worker::Exchange* shared) {
        const auto now=sample();
        validShared=shared!=nullptr;
        if (shared) sampledShared=sampleShared(*shared);
        const auto dot=[](const sl::float3& a,const sl::float3& b) { return a.x*b.x+a.y*b.y+a.z*b.z; };
        if (valid && current.cameraFOV==previous.cameraFOV) {
            const float alignment=dot(previous.cameraFwd,current.cameraFwd);
            if (alignment>0.95f) {
                angleX-=std::atan2(dot(previous.cameraRight,current.cameraFwd),alignment);
                angleY+=std::atan2(dot(previous.cameraUp,current.cameraFwd),alignment);
            } else {
                updates=0;
            }
        } else {
            updates=0;
        }
        history[updates%history.size()]={now,angleX,angleY};
        if (updates>=history.size()-1) {
            const auto& old=history[(updates-window)%history.size()];
            for (uint32_t delay=0;delay<testedDelays;++delay) {
                const auto& first=history[(updates-window-delay)%history.size()].counts;
                const auto& last=history[(updates-delay)%history.size()].counts;
                yawFits[delay].add(static_cast<int32_t>(last.x-first.x),angleX-old.turnX);
                pitchFits[delay].add(static_cast<int32_t>(last.y-first.y),angleY-old.turnY);
            }
            yaw=strongest(yawFits);
            pitch=strongest(pitchFits);
        }
        ++updates;
        sampled=now;
        QueryPerformanceCounter(&sampledAt);
        valid=true;
    }

    Angles late(latewarp_worker::Exchange* shared) const {
        LARGE_INTEGER now{},frequency{};
        QueryPerformanceCounter(&now);
        QueryPerformanceFrequency(&frequency);
        if (!valid || (now.QuadPart-sampledAt.QuadPart)*20>frequency.QuadPart) return {};
        const bool useShared=shared && validShared;
        const auto newest=useShared ? sampleShared(*shared) : sample();
        const auto anchor=useShared ? sampledShared : sampled;
        return {yaw.predict(static_cast<int32_t>(newest.x-anchor.x)),pitch.predict(static_cast<int32_t>(newest.y-anchor.y))};
    }
};
}
