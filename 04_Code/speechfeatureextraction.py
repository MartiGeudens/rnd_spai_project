import numpy as np

# This class turns raw audio samples into compact speech features that are often
# used for classification, speech recognition, and noise analysis.
# The pipeline follows a typical MFCC workflow and adds a simple LPC/VAD helper
# for complementary speech descriptors.
class SpeechFeatureExtractor:
    def __init__(self, sample_rate=16000):
        """Initialize the extractor with the audio sampling rate used throughout processing."""
        # Audio processing steps assume a consistent sampling rate, which is used
        # to convert time-based parameters such as frame duration into sample counts.
        self.sample_rate = sample_rate

    # =========================================================================
    # 1. Filterbank-based cepstral parameters (MFCC)
    # =========================================================================

    # Pre-emphasis is a simple high-pass operation: it boosts the part of the
    # spectrum that usually carries more linguistic information while reducing low
    # frequency drift and DC offsets that are common in recorded speech.
    def pre_emphasis(self, signal, a=0.97):
        """
        Applies a pre-emphasis filter to enhance high frequencies.
        Equation: xp(t) = x(t) - a*x(t-1)
        """
        # The formula x'[n] = x[n] - a * x[n-1] emphasizes changes in the waveform
        # and makes the subsequent spectral analysis more sensitive to formants.
        # 'a' typically takes values between 0.95 and 0.98.
        return np.append(signal[0], signal[1:] - a * signal[:-1])

    # Audio is processed in short overlapping frames so that the signal statistics
    # are more stable than when using the whole recording at once.
    def frame_and_window(self, signal, frame_length_ms=20, frame_shift_ms=10):
        """
        Splits the signal into successive frames and applies a Hamming window.
        """
        # Convert time-based frame settings into sample counts based on the selected
        # sampling rate.
        frame_length = int(round((frame_length_ms / 1000) * self.sample_rate))
        frame_step = int(round((frame_shift_ms / 1000) * self.sample_rate))

        # The number of frames is estimated from the signal length and the hop size.
        signal_length = len(signal)
        num_frames = int(np.ceil(float(np.abs(signal_length - frame_length)) / frame_step))

        # Padding ensures every frame can be extracted without losing trailing samples.
        pad_signal_length = num_frames * frame_step + frame_length
        pad_signal = np.append(signal, np.zeros((pad_signal_length - signal_length)))

        # Building frame indices creates a 2D array where each row is one windowed frame.
        indices = np.tile(np.arange(0, frame_length), (num_frames, 1)) + \
                  np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_length, 1)).T
        frames = pad_signal[indices.astype(np.int32, copy=False)]

        # A Hamming window reduces spectral leakage by tapering the signal at frame edges.
        # The constant 0.53836 is the standard Hamming-window coefficient used in audio work.
        a0 = 0.53836
        n = np.arange(frame_length)
        hamming_window = a0 - (1 - a0) * np.cos(2 * np.pi * n / frame_length)

        return frames * hamming_window

    # FFT converts each frame from the time domain to the frequency domain, and the
    # magnitude squared represents short-term power at each frequency bin.
    def fft_and_modulus(self, frames, N=512):
        """
        Computes the Fast Fourier Transform (FFT) and extracts the power spectrum.
        """
        # The real FFT keeps only the non-redundant half-spectrum, which is sufficient
        # for analyzing real-valued audio signals.
        mag_frames = np.absolute(np.fft.rfft(frames, N))

        # Power spectrum is needed for the Mel filterbank weighting step that follows.
        pow_frames = (1.0 / N) * (mag_frames ** 2)
        return pow_frames

    # The Mel filterbank warps the spectrum into a perceptually motivated scale that
    # better reflects how humans hear frequency differences.
    def apply_mel_filters(self, pow_frames, N=512, num_filters=40):
        """
        Applies a triangular Mel-scale filterbank to smooth the spectrum.
        """
        def hz_to_mel(hz):
            # The Mel-scale approximation models human pitch perception better than linear Hz.
            return 2595 * np.log10(1 + hz / 700.0)

        def mel_to_hz(mel):
            return 700 * (10**(mel / 2595.0) - 1)

        # The filters cover the range from 0 Hz up to the Nyquist frequency.
        low_mel = 0
        high_mel = hz_to_mel(self.sample_rate / 2)
        mel_points = np.linspace(low_mel, high_mel, num_filters + 2)
        hz_points = mel_to_hz(mel_points)

        # Convert frequency points from Hz into FFT bins so that each triangular filter
        # aligns with the correct spectral region.
        bin_points = np.floor((N + 1) * hz_points / self.sample_rate).astype(int)

        fbank = np.zeros((num_filters, int(np.floor(N / 2 + 1))))

        # Each Mel band is a triangular filter; its peak is centered on one FFT bin
        # and it tapers linearly to zero at the neighboring band boundaries.
        for m in range(1, num_filters + 1):
            f_m_minus = bin_points[m - 1]
            f_m = bin_points[m]
            f_m_plus = bin_points[m + 1]

            for k in range(f_m_minus, f_m):
                fbank[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
            for k in range(f_m, f_m_plus):
                fbank[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)

        # The Mel spectrum is the weighted sum of power in each frequency band.
        mel_spectrum = np.dot(pow_frames, fbank.T)
        # A tiny epsilon avoids log(0) during the later cepstral transform.
        mel_spectrum = np.where(mel_spectrum == 0, np.finfo(float).eps, mel_spectrum)
        return mel_spectrum

    # DCT decorrelates the log Mel spectrum and yields MFCC coefficients that capture
    # the smooth spectral envelope while discarding some redundant information.
    def discrete_cosine_transform(self, mel_spectrum, num_ceps=12):
        """
        Takes the log10 of the spectrum and applies a Discrete Cosine Transform (DCT).
        """
        log_spectrum = np.log10(mel_spectrum)
        num_frames, M = log_spectrum.shape
        mfcc = np.zeros((num_frames, num_ceps))

        # The DCT coefficient n is computed from the logarithmic Mel spectrum.
        # The +0.5 term compensates for the zero-based indexing used in NumPy.
        for n in range(num_ceps):
            for m in range(M):
                mfcc[:, n] += log_spectrum[:, m] * np.cos((np.pi / M) * n * (m + 0.5))

        return mfcc

    # CMVN reduces channel and recording variability by normalizing each cepstral
    # coefficient across time, which helps downstream models learn speech patterns
    # rather than unrelated recording artifacts.
    def cmvn(self, mfcc):
        """
        Cepstral Mean Variance Normalization (CMVN) & CMS.
        Minimizes distortion by noise contamination.
        """
        # CMS removes the slowly varying mean from each coefficient, which helps
        # suppress stationary convolutional noise.
        mean = np.mean(mfcc, axis=0)
        mfcc -= mean

        # CMVN then normalizes the coefficient variance to approximately 1.
        std = np.std(mfcc, axis=0)
        mfcc /= (std + 1e-8)
        return mfcc

    # This is the full MFCC extraction pipeline used to convert a waveform into a
    # sequence of normalized cepstral features suitable for further speech analysis.
    def extract_mfcc(self, signal, num_ceps=12):
        """
        Executes the full MFCC pipeline from raw signal to normalized features.
        """
        signal_pre = self.pre_emphasis(signal)
        frames = self.frame_and_window(signal_pre)
        pow_frames = self.fft_and_modulus(frames)
        mel_spectrum = self.apply_mel_filters(pow_frames)
        mfcc = self.discrete_cosine_transform(mel_spectrum, num_ceps=num_ceps)
        mfcc_normalized = self.cmvn(mfcc)
        return mfcc_normalized


    # LPC models a frame as the output of a linear predictor: each sample is
    # estimated from a weighted combination of previous samples. This is useful for
    # capturing the vocal tract shape and its resonant structure.
    def compute_lpc(self, frame, p=10):
        """
        Computes the LPC coefficients and gain variance for a single frame
        using the Levinson-Durbin recursion.

        Args:
            frame: A single windowed audio frame (1D numpy array).
            p: The order of the LPC filter (number of coefficients).

        Returns:
            a: Array of LPC coefficients [1, a_1, a_2, ..., a_p]
            error: The gain variance (prediction error)
        """
        # The autocorrelation sequence R[k] measures how closely the frame resembles
        # a shifted version of itself and provides the basis of the Levinson-Durbin recursion.
        R = np.zeros(p + 1)
        for k in range(p + 1):
            R[k] = np.sum(frame[k:] * frame[:len(frame) - k])

        # Levinson-Durbin iteratively solves the LPC system while keeping the same
        # predictor order and tracking reflection coefficients.
        a = np.zeros(p + 1)
        k_ref = np.zeros(p + 1)  # Reflection coefficients used to update the filter.

        a[0] = 1.0
        error = R[0]

        # A completely silent frame would divide by zero in the recursion, so we
        # return a neutral predictor and zero variance.
        if error == 0.0:
            return a, 0.0

        for i in range(1, p + 1):
            # The reflection coefficient is computed from the autocorrelation values.
            acc = np.sum(a[1:i] * R[i-1:0:-1])
            k_ref[i] = (R[i] - acc) / error

            # Update the predictor coefficients using the new reflection term.
            a[i] = k_ref[i]
            a_prev = a.copy()
            for j in range(1, i):
                a[j] = a_prev[j] - k_ref[i] * a_prev[i - j]

            # The prediction error decreases as the filter better matches the signal.
            error = error * (1 - k_ref[i]**2)

        return a, error

    # =========================================================================
    # 2. LPC-based cepstral parameters
    # =========================================================================

    # This conversion turns LPC coefficients into cepstral coefficients, creating a
    # compact representation analogous to MFCCs but based on the speech model itself.
    def lpc_to_cepstrum(self, lpc_coeffs, gain_variance, num_ceps=12):
        """
        Converts Linear Predictive Coding (LPC) coefficients to Cepstral coefficients.
        Assuming 'lpc_coeffs' is a 1D array where index 'm' is a_m.
        """
        # The predictor order is one less than the number of stored coefficients because
        # the first element is the leading 1.0 term used in the LPC polynomial.
        p = len(lpc_coeffs) - 1
        c = np.zeros(max(num_ceps, p + 1))

        # c0 is proportional to the log variance of the residual energy.
        c[0] = np.log(gain_variance)

        # Recurrence relation: each higher-order cepstral coefficient depends on all
        # lower-order terms and the corresponding LPC predictor coefficients.
        for m in range(1, num_ceps):
            sum_term = 0
            for k in range(1, m):
                # The standard recursion includes the contribution of earlier cepstral
                # coefficients and the predictor coefficient associated with the remaining lag.
                if m - k <= p:
                    sum_term += (k / m) * c[k] * lpc_coeffs[m - k]

            a_m = lpc_coeffs[m] if m <= p else 0
            c[m] = a_m + sum_term

        return c[:num_ceps]

    # =========================================================================
    # 3. Voice Activity Detection (VAD)
    # =========================================================================

    # VAD decides which frames contain active speech by comparing their energy to a
    # threshold. Frames below the threshold are likely silence or noise.
    def voice_activity_detection(self, frames, energy_threshold=0.01):
        """
        A simple energy-based VAD approach as mentioned in the article.
        Discards frames that do not contain speech by measuring frame energy.
        """
        # Energy is computed by averaging the squared samples in each frame.
        energies = np.sum(frames ** 2, axis=1) / frames.shape[1]

        # A frame is marked as speech when its energy exceeds the configured threshold.
        speech_frames_mask = energies > energy_threshold

        # Only the active frames are kept, which reduces the amount of non-speech data.
        active_frames = frames[speech_frames_mask]

        return active_frames, speech_frames_mask