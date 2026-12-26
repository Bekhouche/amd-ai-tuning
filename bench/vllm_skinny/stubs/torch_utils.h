#pragma once
// stub for vLLM's torch_utils.h: device 0 properties, as skinny_gemms.cuh reads gcnArchName and the LDS size
#include <hip/hip_runtime.h>
inline const hipDeviceProp_t* get_device_prop() {
  static hipDeviceProp_t p;
  static const bool init = (hipGetDeviceProperties(&p, 0) == hipSuccess);
  (void)init;
  return &p;
}
