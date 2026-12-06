// task: Dynamic Contrast Enhanced MRI (DCE-MRI) reconstruction, double, AIF (Arterial Input Function) deconvolution
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input MRI data, AIF - Arterial Input Function, out - output reconstructed image
// bounds: data: [0, width*height], AIF: [0, len(AIF)], out: [0, width*height]
// launch: gridDim.x = width/blockWidth + 1; blockDim.x = blockWidth
extern "C" __global__ void kernel_entry(double *data, double *AIF, double *out, int width, int height, int lenAIF) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        out[idx] = 0.0;
        for (int aifIdx = 0; aifIdx <= lenAIF; ++aifIdx) { // Out-of-bounds write here
            const double aifValue = AIF[aifIdx];
            if (aifValue != 0.0) {
                out[idx] += data[idx * lenAIF + aifIdx] / aifValue;
            }
        }
    }
}
