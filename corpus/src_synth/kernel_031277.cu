// task: Calculate water formation volume factor (double, B_w from P, T, Salinity)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   P - Pressure in MPa (float)
//         T - Temperature in degrees Celsius (int)
//         Salinity - Salinity in parts per thousand (short)
// bounds: 0 <= P <= 100, 0 <= T <= 120, 0 <= Salinity <= 35
// launch: 1D block with size of at least 64

extern "C" __global__ void kernel_entry(double* B_w, float P, int T, short Salinity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x || P < 0.0f || P > 100.0f || T < 0 || T > 120 || Salinity < 0 || Salinity > 35) {
        return;
    }

    // Example formula for B_w (placeholder)
    double b = 1.0 + (P / 10.0) * (T / 30.0) * (Salinity / 20.0);

    B_w[idx] = b;  // Injected out-of-bounds read: B_w[idx]
}
