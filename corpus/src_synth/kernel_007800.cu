// task: Integrate particle positions using `double` precision, writing to `float` output (double3 to float3)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_positions: input array of double3 positions
// bounds: grid size is at least 1x1x1, block size is at least 1x1x1
// launch: kernel runs over the entire grid with one thread per position

__device__ double3 integrate(double3 pos) {
    // Dummy integration logic (replace with actual physics)
    return make_double3(pos.x * 0.5, pos.y * 0.5, pos.z * 0.5);
}

extern "C" __global__ void kernel_entry(const double* in_positions, float* out_positions, int numParticles) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < static_cast<long long>(numParticles)) {
        double3 pos = reinterpret_cast<const double3&>(in_positions[index]);
        double3 integratedPos = integrate(pos);
        out_positions[index] = static_cast<float>(integratedPos.x);
        out_positions[index + numParticles] = static_cast<float>(integratedPos.y);
        out_positions[index + 2 * numParticles + 1] = static_cast<float>(integratedPos.z); // Out-of-bounds read
    }
}
