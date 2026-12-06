// task: Calculate Euclidean distance from each pixel to nearest foreground pixel (initial pass)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   imgW - width of the image in pixels (unsigned int)
//         imgH - height of the image in pixels (unsigned int)
//         imgData - input/output image data, 1 channel (float*)
//         fgMask - foreground mask, 1 channel (char*)
// bounds: imgW and imgH are positive
// launch: grid-stride loop over all pixels

__device__ float euclideanDistance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(unsigned int imgW, unsigned int imgH, float* imgData, char* fgMask) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= imgW || y >= imgH) return;

    if (fgMask[y * imgW + x] == 1) {
        imgData[y * imgW + x] = 0.0f; // Foreground pixels have distance 0 to themselves
        return;
    }

    float minDist = __FLT_MAX__;
    for (unsigned int i = 0; i <= imgW; ++i) { // Change here: remove bounds check
        if (fgMask[i] == 1) {
            minDist = fmin(minDist, euclideanDistance(x, y, i, y));
        }
    }

    for (unsigned int j = 0; j < imgH; ++j) {
        if (fgMask[j * imgW + x] == 1) {
            minDist = fmin(minDist, euclideanDistance(x, y, x, j));
        }
    }

    imgData[y * imgW + x] = minDist;
}
