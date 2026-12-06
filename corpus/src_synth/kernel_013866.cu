// task: Float 2D Canny edge detection (non-maximal suppression step)
// injection_type: oob_read

// args:   inImage: input image, outImage: output image, width: width of image, height: height of image
// bounds: 0 <= x < width, 0 <= y < height
// launch: (blockDim.x * gridDim.x >= width) && (blockDim.y * gridDim.y >= height)

extern "C" __global__ void kernel_entry(float* inImage, float* outImage, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Calculate indices of neighboring pixels
        const long long idx = static_cast<long long>(y) * width + x;
        const long long idxNorth = idx - width;
        const long long idxSouth = idx + width;
        const long long idxWest = idx - 1;  // Modified: shift index by +1
        const long long idxEast = idx + 1;
        const long long idxNorthWest = idxNorth - 1;
        const long long idxNorthEast = idxNorth + 1;
        const long long idxSouthWest = idxSouth - 1;
        const long long idxSouthEast = idxSouth + 1;

        // Check bounds for neighbors
        if (idxNorth >= 0) {
            float north = inImage[idxNorth];
            float northEast = idxEast < width ? inImage[idxNorthEast] : north;
            float east = idxEast < width ? inImage[idxEast] : northEast;
            float southEast = idxSouth < height * width ? inImage[idxSouthEast] : east;
            float south = idxSouth < height * width ? inImage[idxSouth] : southEast;
            float southWest = idxWest >= 0 ? inImage[idxSouthWest] : south;
            float west = idxWest >= 0 ? inImage[idxWest] : southWest;
            float northWest = idxNorthWest >= 0 ? inImage[idxNorthWest] : west;

            // Perform non-maximal suppression
            if (inImage[idx] > north && inImage[idx] > east) {
                outImage[idx] = inImage[idx];
            } else if (inImage[idx] > east && inImage[idx] > south) {
                outImage[idx] = inImage[idx];
            } else if (inImage[idx] > south && inImage[idx] > west) {
                outImage[idx] = inImage[idx];
            } else if (inImage[idx] > west && inImage[idx] > north) {
                outImage[idx] = inImage[idx];
            } else if (inImage[idx] > northEast && inImage[idx] > southWest) {
                outImage[idx] = inImage[idx];
            } else if (inImage[idx] > southEast && inImage[idx] > northWest) {
                outImage[idx] = inImage[idx];
            } else {
                outImage[idx] = 0.0f;
            }
        } else {
            outImage[idx] = inImage[idx];
        }
    }
}
