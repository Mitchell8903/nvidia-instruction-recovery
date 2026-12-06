// task: Block matching (SATD, 8x8 block, half-pixel search)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   refFrame[width*height], currFrame[width*height]
// bounds: width >= 16, height >= 16
// launch: (width+7)/8 * (height+7)/8

extern "C" __global__ void kernel_entry(char* refFrame, char* currFrame, int width, int height) {
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int refBaseX = bx * 8 - 4;
    const int refBaseY = by * 8 - 4;
    const int currBaseX = (bx * 8 + tx) / 2;
    const int currBaseY = (by * 8 + ty) / 2;

    if (currBaseX < 0 || currBaseY < 0 || currBaseX >= width || currBaseY >= height) {
        return;
    }

    char bestPel = 0;
    int bestCost = INT_MAX;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int refX = refBaseX + dx;
            const int refY = refBaseY + dy;

            if (refX < 0 || refY < 0 || refX >= width || refY >= height) {
                continue;
            }

            char currPel = currFrame[currBaseY * width + currBaseX]; // Unchanged
            char refPel = refFrame[refY * width + refX + 1]; // Out-of-bounds read
            int cost = abs(currPel - refPel);

            if (cost < bestCost) {
                bestPel = currPel;
                bestCost = cost;
            }
        }
    }

    currFrame[currBaseY * width + currBaseX] = bestPel;
}
