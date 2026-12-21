#pragma once
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <dlfcn.h>
#include <mutex>
#include <unordered_map>

static uint64_t uc_offset(int device) {
    auto enabled = [](const char *name) {
        const char *flag = std::getenv(name);
        return flag && std::strcmp(flag,"1")==0;
    };
    if (device<0 || !enabled("T13_UC_BYPASS") || !enabled("AUTO_USE_UC_MEMORY")) return 0;
    static std::mutex lock;
    static std::unordered_map<int,uint64_t> known;
    const std::lock_guard<std::mutex> guard(lock);
    auto found = known.find(device);
    if (found!=known.end()) return found->second;
    using Query = int (*)(int32_t,uint64_t *);
    auto get = reinterpret_cast<Query>(dlsym(RTLD_DEFAULT,"rtGetL2CacheOffset"));
    uint64_t offset=0;
    if (!get || get(device,&offset)!=0 || !offset || offset%32) return 0;
    known.emplace(device,offset);
    return offset;
}
