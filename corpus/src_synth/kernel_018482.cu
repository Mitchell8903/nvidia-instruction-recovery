// task: Extract feature map regions based on RoIs (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   roi_data: float array of RoIs with format [x, y, width, height]
//         input_feature_map: float pointer to input feature map
//         output_feature_map: float pointer to output feature map
// bounds: roi_data size is (num_rois * 4), input_feature_map and output_feature_map are large enough to hold the results
// launch: gridDim.x = num_blocks, blockDim.x = threads_per_block

__device__ void copy_region(float* src, float* dst, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        dst[y * width + x] = src[y * width + x];
    }
}

extern "C" __global__ void kernel_entry(float* roi_data, float* input_feature_map, float* output_feature_map, int num_rois, int feature_width, int feature_height) {
    extern __shared__ float shared_buffer[];

    int roi_index = blockIdx.x;
    if (roi_index >= num_rois) return;

    int roi_x = __float2int_rn(roi_data[roi_index * 4]);
    int roi_y = __float2int_rn(roi_data[roi_index * 4 + 1]);
    int roi_width = __float2int_rn(roi_data[roi_index * 4 + 2]);
    int roi_height = __float2int_rn(roi_data[roi_index * 4 + 3]);

    if (roi_x < 0 || roi_y < 0 || roi_x + roi_width > feature_width || roi_y + roi_height > feature_height) return;

    int src_start = (roi_y * feature_width + roi_x) * sizeof(float);
    int dst_start = ((blockIdx.y * blockDim.y + threadIdx.y) * feature_width + blockIdx.x * blockDim.x + threadIdx.x) * sizeof(float);

    copy_region(input_feature_map + src_start / sizeof(float), output_feature_map + dst_start / sizeof(float) + 1, roi_width, roi_height); // OOB WRITE
}
