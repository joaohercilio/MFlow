#ifndef MFLOW_CHECK_HPP
#define MFLOW_CHECK_HPP

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <string>

#define HIP_CHECK(cmd)                                              \
    do {                                                            \
        const auto status = (cmd);                                  \
        if (status != hipSuccess) {                                 \
            std::printf("HIP error %s:%d: %s\n", __FILE__, __LINE__,\
                   hipGetErrorString(status));                      \
            exit(EXIT_FAILURE);                                     \
        }                                                           \
    } while (0)

struct DeviceInfo
{
    std::string name;
    std::string arch;
    size_t memoryMB = 0;
};

inline DeviceInfo deviceInfo()
{
    int id = 0;
    HIP_CHECK(hipGetDevice(&id));

    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, id));

    DeviceInfo info;
    info.name = prop.name;
#if defined(__HIP_PLATFORM_AMD__)
    info.arch = prop.gcnArchName;
#endif
    info.memoryMB = prop.totalGlobalMem / (1024 * 1024);
    return info;
}

#endif //MFLOW_CHECK_HPP
