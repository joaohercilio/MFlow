#ifndef MFLOW_CHECK_HPP
#define MFLOW_CHECK_HPP

#include <hip/hip_runtime_api.h>
#include <cstdio>
#include <cstdlib>

#define HIP_CHECK(cmd)                                             \
    do {                                                           \
        if (cmd != hipSuccess) {                                   \
            printf("HIP error %s:%d: %s\n", __FILE__, __LINE__,    \
                   hipGetErrorString(cmd));                        \
            exit(EXIT_FAILURE);                                    \
        }                                                          \
    } while (0)


#endif //MFLOW_CHECK_HPP
