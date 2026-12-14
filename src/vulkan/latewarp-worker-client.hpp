#pragma once

#include "latewarp-worker-protocol.hpp"
#include <windows.h>
#include <algorithm>
#include <array>
#include <cwchar>
#include <stdexcept>
#include <string>
#include <vector>

namespace latewarp_worker {

class WinHandle {
public:
    HANDLE value{};
    WinHandle() = default;
    explicit WinHandle(HANDLE handle) : value(handle) {}
    WinHandle(const WinHandle&) = delete;
    WinHandle& operator=(const WinHandle&) = delete;
    ~WinHandle() { if (value) CloseHandle(value); }
};

inline std::vector<wchar_t> workerEnvironment() {
    // The worker has no swapchain. Keep its Vulkan devices separate from
    // process-specific overlays and the explicit ReShade/bridge manifests.
    LPWCH environment = GetEnvironmentStringsW();
    if (!environment) throw std::runtime_error("Could not read environment for Frame Warp worker");
    std::vector<std::wstring> entries;
    try {
        for (const auto* p = environment; *p; p += wcslen(p)+1) {
            if (_wcsnicmp(p,L"VK_INSTANCE_LAYERS=",19) && _wcsnicmp(p,L"VK_LAYER_PATH=",14)
                && _wcsnicmp(p,L"VK_LOADER_LAYERS_",17) && _wcsnicmp(p,L"RESHADE_BASE_PATH_OVERRIDE=",27))
                entries.emplace_back(p);
        }
    } catch (...) {
        FreeEnvironmentStringsW(environment);
        throw;
    }
    FreeEnvironmentStringsW(environment);
    entries.emplace_back(L"VK_LOADER_LAYERS_DISABLE=~implicit~");
    std::sort(entries.begin(),entries.end(),[](const auto& a,const auto& b){return _wcsicmp(a.c_str(),b.c_str())<0;});
    std::vector<wchar_t> block;
    for (const auto& entry : entries) block.insert(block.end(),entry.c_str(),entry.c_str()+entry.size()+1);
    block.push_back(L'\0');
    return block;
}

class Client {
public:
    Exchange* exchange{};
    Client() = default;
    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;
    ~Client() {
        if (stop.value) SetEvent(stop.value);
        if (process.value && WaitForSingleObject(process.value,5000) == WAIT_TIMEOUT)
            TerminateProcess(process.value,2);
        if (exchange) UnmapViewOfFile(exchange);
    }

    void launch(const std::wstring& executable, const Exchange& initial) {
        mapping.value=CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,sizeof(Exchange),nullptr);
        request.value=CreateEventW(nullptr,FALSE,FALSE,nullptr);
        response.value=CreateEventW(nullptr,FALSE,FALSE,nullptr);
        stop.value=CreateEventW(nullptr,TRUE,FALSE,nullptr);
        if (!mapping.value || !request.value || !response.value || !stop.value)
            throw std::runtime_error("Could not allocate worker exchange handles");
        exchange=static_cast<Exchange*>(MapViewOfFile(mapping.value,FILE_MAP_READ|FILE_MAP_WRITE,0,0,sizeof(Exchange)));
        if (!exchange) throw std::runtime_error("Could not map worker exchange");
        *exchange=initial;
        exchange->parentProcessId=GetCurrentProcessId();
        exchange->request=reinterpret_cast<uintptr_t>(request.value);
        exchange->response=reinterpret_cast<uintptr_t>(response.value);
        exchange->stop=reinterpret_cast<uintptr_t>(stop.value);
        std::array<HANDLE,6+static_cast<size_t>(Texture::count)> inherited{mapping.value,request.value,response.value,stop.value,
            reinterpret_cast<HANDLE>(exchange->inputReady),reinterpret_cast<HANDLE>(exchange->outputReady)};
        for (size_t i = 0; i < std::size(exchange->texture); ++i)
            inherited[i+6]=reinterpret_cast<HANDLE>(exchange->texture[i].handle);
        size_t inheritable=0;
        for (; inheritable < inherited.size(); ++inheritable) {
            if (!SetHandleInformation(inherited[inheritable],HANDLE_FLAG_INHERIT,HANDLE_FLAG_INHERIT)) break;
        }
        if (inheritable != inherited.size()) {
            for (size_t i = 0; i < inheritable; ++i)
                SetHandleInformation(inherited[i],HANDLE_FLAG_INHERIT,0);
            throw std::runtime_error("Could not allow the worker to inherit its specific graphics handles");
        }

        auto environment=workerEnvironment();
        SIZE_T size{};
        InitializeProcThreadAttributeList(nullptr,1,0,&size);
        std::vector<unsigned char> attributes(size);
        STARTUPINFOEXW startup{};
        startup.StartupInfo.cb=sizeof(startup);
        startup.lpAttributeList=reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributes.data());
        const bool attributesInitialized=InitializeProcThreadAttributeList(startup.lpAttributeList,1,0,&size);
        const bool allowlisted=attributesInitialized && UpdateProcThreadAttribute(startup.lpAttributeList,0,
            PROC_THREAD_ATTRIBUTE_HANDLE_LIST,inherited.data(),sizeof(inherited),nullptr,nullptr);
        std::wstring command=L"\""+executable+L"\" "+std::to_wstring(reinterpret_cast<uintptr_t>(mapping.value));
        const auto directory=executable.substr(0,executable.find_last_of(L"/\\"));
        PROCESS_INFORMATION child{};
        const bool started=allowlisted && CreateProcessW(executable.c_str(),command.data(),nullptr,nullptr,TRUE,
            EXTENDED_STARTUPINFO_PRESENT|CREATE_UNICODE_ENVIRONMENT|CREATE_NO_WINDOW,
            environment.data(),directory.c_str(),&startup.StartupInfo,&child);
        if (attributesInitialized) DeleteProcThreadAttributeList(startup.lpAttributeList);
        for (auto value : inherited) SetHandleInformation(value,HANDLE_FLAG_INHERIT,0);
        if (!started) throw std::runtime_error("Could not launch Frame Warp worker");
        process.value=child.hProcess;
        CloseHandle(child.hThread);
        if (!waitFor(State::ready,25000))
            throw std::runtime_error(exchange->error[0] ? exchange->error : "Frame Warp worker did not become ready");
    }

    void requestFrame() {
        MemoryBarrier();
        if (!SetEvent(request.value)) throw std::runtime_error("Could not signal Frame Warp worker");
    }

    bool waitFor(State expected,DWORD milliseconds) const {
        const HANDLE events[]{response.value,process.value};
        if (WaitForMultipleObjects(static_cast<DWORD>(std::size(events)),events,FALSE,milliseconds)!=WAIT_OBJECT_0)
            return false;
        MemoryBarrier();
        return exchange->state==expected;
    }

private:
    WinHandle mapping,request,response,stop,process;
};

}
