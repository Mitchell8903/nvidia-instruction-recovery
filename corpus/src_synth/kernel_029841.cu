// task: JFA finalization: calculate true double Euclidean distance from 3D JFA output.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   out: output array to store distances, float*; in1: first input array, float*; in2: second input array, float*
// bounds: out is at least as large as in1 and in2; both in1 and in2 are at least length 3
// launch: gridDim.x * blockDim.x should be equal to the number of triplets in in1 and in2

extern "C" __global__ void kernel_entry(float* out, const float* in1, const float* in2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 3 * gridDim.x * blockDim.x / 3) { // Ensure we don't access out of bounds
        float x1 = in1[3 * idx];
        float y1 = in1[3 * idx + 1];
        float z1 = in1[3 * idx + 2];
        float x2 = in2[3 * idx]; // OOB read here, as the upper bound is inclusive
        float y2 = in2[3 * idx + 1];
        float z2 = in2[3 * idx + 2];

        float dx = x2 - x1;
        float dy = y2 - y1;
        float dz = z2 - z1;

        out[idx] = sqrt(dx * dx + dy * dy + dz * dz);
    }
}
