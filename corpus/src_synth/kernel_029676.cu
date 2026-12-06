// task: Store nearest 2D site ID and distance using float weighted Euclidean distance.
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(char* sites, float* distances, float* weights, int num_sites) {
    long long site_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (site_idx >= num_sites) {
        return;
    }
    
    float min_distance = 1.0e38f; // Initialize to a large value
    char nearest_site_id = -1;
    
    for (int i = 0; i < num_sites; ++i) {
        if (i == site_idx) {
            continue; // Skip comparing with itself
        }
        
        float dx = static_cast<float>(*(reinterpret_cast<char*>(&sites[i * 2])) - *(reinterpret_cast<char*>(&sites[site_idx * 2]))) / 256.0f;
        float dy = static_cast<float>(*(reinterpret_cast<char*>(&sites[i * 2 + 1])) - *(reinterpret_cast<char*>(&sites[site_idx * 2 + 1]))) / 256.0f;
        
        float distance_squared = dx * dx + dy * dy;
        float weighted_distance = distance_squared * weights[i];
        
        if (weighted_distance < min_distance) {
            min_distance = weighted_distance;
            nearest_site_id = static_cast<char>(i);
        }
    }
    
    distances[site_idx] = min_distance; // WAW race introduced here
    sites[site_idx + num_sites] = nearest_site_id; // Store the nearest site ID after a certain offset in the array
}
