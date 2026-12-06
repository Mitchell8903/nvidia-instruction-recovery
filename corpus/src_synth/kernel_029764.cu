// task: JFA to color Voronoi regions based on site ID (float).
// injection_type: war_data_race

// args:   input: float* - input sites, output: char* - output colors, numSites: int - number of sites, imgWidth: int - image width, imgHeight: int - image height
// bounds: Assumes input and output arrays are allocated and accessible on the device. numSites > 0, imgWidth > 0, imgHeight > 0
// launch: gridDim.x * blockDim.x >= imgWidth, gridDim.y * blockDim.y >= imgHeight

extern "C" __global__ void kernel_entry(float* input, char* output, int numSites, int imgWidth, int imgHeight) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= imgWidth || idy >= imgHeight) return;

    float minDist = __FLT_MAX__;
    char minSiteID = -1;

    for (int i = 0; i < numSites; ++i) {
        const float* site = input + i * 2;
        const float distX = idx - site[0];
        const float distY = idy - site[1];
        const float dist = sqrt(distX * distX + distY * distY);

        if (dist < minDist) {
            minDist = dist;
            // Missing __syncthreads() here
            minSiteID = i;
        }
    }

    output[idy * imgWidth + idx] = static_cast<char>(minSiteID);
}
