// task: Calculate angle between two particle momentum vectors (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* momenta1, float* momenta2, float* angles, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float px1 = momenta1[idx * 3];
    float py1 = momenta1[idx * 3 + 1];
    float pz1 = momenta1[idx * 3 + 2];

    float px2 = momenta2[idx * 3];
    float py2 = momenta2[idx * 3 + 1];
    float pz2 = momenta2[idx * 3 + 2];

    float dot_product = px1 * px2 + py1 * py2 + pz1 * pz2;

    float mag1 = sqrtf(px1 * px1 + py1 * py1 + pz1 * pz1);
    float mag2 = sqrtf(px2 * px2 + py2 * py2 + pz2 * pz2);

    float cos_theta = dot_product / (mag1 * mag2);

    // Clamp to avoid acos domain issues
    cos_theta = max(-1.0f, min(1.0f, cos_theta));

    // Remove the if check to allow multiple threads to write to the same address
    angles[idx] = acosf(cos_theta);  // WAW race here
}
