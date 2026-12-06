// task: Batched RoI Align (half)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    int* roi_indices,
    float* output,
    int num_rois,
    int height_in,
    int width_in,
    int channels,
    int pooled_height,
    int pooled_width,
    float spatial_scale
) {
    // args:   input - input features, roi_indices - ROI indices, output - output features
    // bounds: num_rois > 0, height_in > 0, width_in > 0, channels > 0, pooled_height > 0, pooled_width > 0, spatial_scale > 0
    // launch: gridDim.x * blockDim.x >= num_rois

    int roi_idx = blockIdx.x;
    if (roi_idx >= num_rois) {
        return;
    }

    int batch_index = roi_indices[4 * roi_idx];
    int roi_batch_index = roi_indices[4 * roi_idx + 1];
    float roi_start_h = spatial_scale * roi_indices[4 * roi_idx + 2];
    float roi_end_h = spatial_scale * (roi_indices[4 * roi_idx + 3] - 1);
    float roi_start_w = spatial_scale * roi_indices[4 * roi_idx + 4];
    float roi_end_w = spatial_scale * (roi_indices[4 * roi_idx + 5] - 1);

    int output_h = blockIdx.y;
    int output_w = threadIdx.x;

    if (output_h >= pooled_height || output_w >= pooled_width) {
        return;
    }

    float h0 = roi_start_h + (float)output_h * (roi_end_h - roi_start_h) / pooled_height;
    float w0 = roi_start_w + (float)output_w * (roi_end_w - roi_start_w) / pooled_width;

    int h0_c = floor(h0);
    int w0_c = floor(w0);

    float fraction_h = h0 - h0_c;
    float fraction_w = w0 - w0_c;

    if (h0_c < 0 || h0_c >= height_in - 1 || w0_c < 0 || w0_c >= width_in - 1) {
        output[batch_index * channels * pooled_height * pooled_width +
                output_h * pooled_width + output_w] = 0;
    } else {
        int idx = batch_index * channels * height_in * width_in + h0_c * width_in + w0_c;
        float val11 = input[idx];
        idx += width_in;
        float val21 = input[idx];
        idx += height_in * width_in;
        float val12 = input[idx];
        idx++;
        float val22 = input[idx];

        output[batch_index * channels * pooled_height * pooled_width +
                output_h * pooled_width + output_w] = fraction_h * (fraction_w * val22 + (1 - fraction_w) * val12) +
                                                        (1 - fraction_h) * (fraction_w * val21 + (1 - fraction_w) * val11);
    }
}
