import numpy as np

def preprocess_data(filename, window_size=15):
    # Load accelerometer data 
    raw_data = np.loadtxt(filename, delimiter=';', skiprows=1)

    # Keep only x, y, z acceleration columns 
    data = raw_data[:, 1:] 
    
    # Remove noisy samples at the beginning and end
    data_trimmed = data[100:-100]

    # Compute acceleration magnitude 
    magnitude = np.sqrt(np.sum(data_trimmed**2, axis=1))

    # Smooth the magnitude with a moving average
    smoothed_mag = np.convolve(magnitude, np.ones(window_size)/window_size, mode='valid')

    # Compute rolling standard deviation 
    rolling_std = np.array([
        np.std(magnitude[t : t + window_size]) 
        for t in range(len(magnitude) - window_size + 1)
    ])

    # Final feature vector 
    final_features = np.hstack((smoothed_mag[:, None], rolling_std[:, None]))

    return final_features