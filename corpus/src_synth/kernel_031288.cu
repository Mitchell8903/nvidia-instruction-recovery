// task: Calculate Z-factor for natural gas (double, using Beggs-Brill correlation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p_res: reservoir pressure in psia (float)
//         p_bub: bubble point pressure in psia (float)
//         t_res: reservoir temperature in degrees Rankine (float)
// bounds: 0 <= p_res, p_bub; p_res > p_bub; 450 <= t_res <= 1000
// launch: grid-stride loop with max blocks 65535 and max threads per block 1024

extern "C" __global__ void kernel_entry(double* z_factors, float p_res, float p_bub, float t_res) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) {
        double b = -396.0 + 2.737 * t_res;
        double c = -104800.0 / p_bub;
        double d = 10.085 * log(p_res);
        z_factors[0] = (b * exp(c * d)) / (p_res * p_res); // Out-of-bounds write
    }
}
