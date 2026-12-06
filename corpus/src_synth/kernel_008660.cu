// task: Batch image scaling (float, bilinear, multiple frames)
// injection_type: raw_data_race

// args:   src: input image data, dest: output image data, srcW: source width, srcH: source height, destW: destination width, destH: destination height, scaleFactorX: horizontal scale factor, scaleFactorY: vertical scale factor
// bounds: srcW * srcH <= 2^31 - 1, destW * destH <= 2^31 - 1
// launch: gridDim.x = (destW + blockDim.x - 1) / blockDim.x, gridDim.y = (destH + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(float* src, float* dest, int srcW, int srcH, int destW, int destH, float scaleFactorX, float scaleFactorY) {
    const int destIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (destIdx >= destW * destH) return;

    const int destX = destIdx % destW;
    const int destY = destIdx / destW;

    const float srcX = destX / scaleFactorX;
    const float srcY = destY / scaleFactorY;

    const int x0 = static_cast<int>(srcX);
    const int y0 = static_cast<int>(srcY);
    const float fx = srcX - x0;
    const float fy = srcY - y0;

    const int x1 = (x0 + 1 < srcW) ? x0 + 1 : x0;
    const int y1 = (y0 + 1 < srcH) ? y0 + 1 : y0;

    // Remove __syncthreads() to introduce the race
    float topLeft = src[y0 * srcW + x0];
    float topRight = src[y0 * srcW + x1];
    float bottomLeft = src[y1 * srcW + x0];
    float bottomRight = src[y1 * srcW + x1];

    // Move __syncthreads() before the write to introduce the race
    const float interpolatedValue = (topLeft * (1.0f - fx) + topRight * fx) * (1.0f - fy)
                                  + (bottomLeft * (1.0f - fx) + bottomRight * fx) * fy;

    dest[destIdx] = interpolatedValue;
}
