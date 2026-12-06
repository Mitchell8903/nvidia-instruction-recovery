// task: Generate anchor boxes for multiple feature map scales (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   anchors_out: output buffer for anchor boxes (float*), 
//        scales:      input array of scales (float*), 
//        aspect_ratios: input array of aspect ratios (float*), 
//        num_scales:  number of scale values (int), 
//        num_aspect_ratios: number of aspect ratio values (int)
// bounds: scales and aspect_ratios must be non-empty, anchors_out must have enough space
// launch: grid-stride loop over all anchor boxes, block size flexible

__device__ float calculate_anchor_box(float scale, float aspect_ratio) {
    return scale * sqrtf(aspect_ratio);
}

extern "C" __global__ void kernel_entry(
    float* anchors_out, 
    const float* scales, 
    const float* aspect_ratios, 
    int num_scales, 
    int num_aspect_ratios
) {
    long long anchor_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (anchor_index >= num_scales * num_aspect_ratios) {
        return;
    }

    int scale_idx = anchor_index / num_aspect_ratios;
    int aspect_ratio_idx = anchor_index % num_aspect_ratios;

    float scale = scales[scale_idx];
    float aspect_ratio = aspect_ratios[aspect_ratio_idx];

    if (threadIdx.x < 32) {
        anchors_out[anchor_index * 4 + 0] = -calculate_anchor_box(scale, aspect_ratio);
        anchors_out[anchor_index * 4 + 1] = -calculate_anchor_box(scale, 1.0f / aspect_ratio);
        __syncthreads();
    }

    anchors_out[anchor_index * 4 + 2] = calculate_anchor_box(scale, aspect_ratio);
    anchors_out[anchor_index * 4 + 3] = calculate_anchor_box(scale, 1.0f / aspect_ratio);
}
