#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace turn9 {
// Each torchrun process binds one device. Python resolves its torch_npu
// properties before loading the libraries. Direct callers default to 20.
inline int aic_count() {
    const char *value = std::getenv("T14_AIC_CORES");
    return value && std::strcmp(value, "24") == 0 ? 24 : 20;
}
inline int fa_count(int detected, int64_t workspaceBytes, int64_t bytesPerCore) {
    return detected == 24 && workspaceBytes >= 24LL * bytesPerCore ? 24 : 20;
}
}  // namespace turn9
