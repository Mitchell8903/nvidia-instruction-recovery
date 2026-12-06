// task: Compute geodesic distance between two points on a mask (`float` output, single path)
// injection_type: safe

#include <cuda_runtime.h>

// args:   mask: input mask (char), src: source index (int), dst: destination index (int)
// bounds: mask is at least as large as max(src, dst)
// launch: grid-stride loop, 1D block size

extern "C" __global__ void kernel_entry(char* mask, int src, int dst, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx != 0) return; // Only compute for thread 0
    
    const int width = static_cast<int>(sqrt(static_cast<float>(gridDim.x * blockDim.x)));
    const int height = gridDim.x * blockDim.x / width;
    
    float distance = -1.0f;
    bool found_path = false;
    
    for (int i = src; i >= 0 && !found_path; --i) {
        if (mask[i] != 0) continue;
        for (int j = dst; j < width * height && !found_path; ++j) {
            if (mask[j] != 0) continue;
            const int dx = abs(i % width - j % width);
            const int dy = abs(i / width - j / width);
            if (dx + dy == 1) {
                distance = static_cast<float>(dx + dy);
                found_path = true;
            }
        }
    }
    
    output[0] = distance;
}
