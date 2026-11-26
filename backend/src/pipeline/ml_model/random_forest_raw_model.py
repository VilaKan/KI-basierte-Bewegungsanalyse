import random
import joblib
from typing import override
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from scipy.signal import find_peaks
from scipy.stats import entropy as scipy_entropy


from src.pipeline.motion_trigger.motion_trigger import MotionSegment

from .ml_model import MLModel
#from ..utils.doppler_algo.doppler_algo import DopplerAlgo


class RandomForestRawModel(MLModel):
    MODEL_PATH = './src/pipeline/ml_model/trained_models/random_forest_raw_model.joblib'

    FEATURE_NAMES = [
        "mean_diff", "active_frames", "std_diff", "active_ratio",
        "half_ratio", "energy_start", "energy_mid", "energy_end",
        "energy_balance", "trend", "num_peaks", "dominant_peak",
        "energy_active", "roughness",
        "ant_asym_12", "ant_asym_13", "ant_asym_23", "ant_asym_total",
        "corr_12", "corr_13", "corr_23", "mean_corr",
        "spec_entropy", "fd_entropy"
    ]
    def __init__(self, training_data_path: str):
        super().__init__()
        if Path.exists(self.MODEL_PATH):
            print('saved model found')
            self.model_ = joblib.load(self.MODEL_PATH)
        else:
            print('no model found - training')
            self.training_data_path_ = training_data_path
            self.model_ = RandomForestClassifier(n_estimators=300, min_samples_split=20, min_samples_leaf=1,
                                                 max_features='sqrt', max_depth=30)
            self.csv_df_ = pd.read_csv(self.training_data_path_ / 'training_data.csv')
            self.train()

    @override
    def predict(self, motion_segment: MotionSegment) -> float:
        print("--- Starting to Predict ---")
        data: np.array = np.stack([frame.data for frame in motion_segment.frames], axis=0)

        features = self.feature_extraction(data)
        feature_df = pd.DataFrame(
            [features],
            columns=self.FEATURE_NAMES
        )
        probability = self.model_.predict_proba(feature_df)
        print("--- Finished to Predict ---")

        return probability[0, 1]

    def train(self):
        print("--- Starting to Extract Features ---")
        # contains the features for all
        training_df: pd.DataFrame = self.training_data_feature_extraction()
        features = self.FEATURE_NAMES
        X = training_df[features]
        y = training_df['annotation']

        print("--- Starting to fit Model ---")
        self.model_.fit(X=X, y=y)
        print("--- Finished to Train Model ---")

        joblib.dump(self.model_, self.MODEL_PATH)

    def training_data_feature_extraction(self) -> pd.DataFrame:
        num_training_recs = self.csv_df_.shape[0]

        #doppler_range_feature_names = ['mean_motion', 'std_motion', 'max_motion', 'min_motion']
        #df = pd.DataFrame(columns=['filename', *doppler_range_feature_names, 'annotation'])

        df = pd.DataFrame(columns=['filename', *self.FEATURE_NAMES, 'annotation'])

        for i in range(num_training_recs):
            filename = (self.csv_df_.iloc[i].radar_npy).split('/')[-1]
            npy_path = Path(self.training_data_path_) / "radar" / filename
            data = np.load(npy_path)

            features = self.feature_extraction(data)
            new_row = {'filename': filename,
                       'annotation': self.csv_df_.iloc[i].annotation}
            new_row.update(features)
            df.loc[len(df)] = new_row
        return df

    def feature_extraction(self, radar_data: np.array) -> dict:
        features = dict()
        features.update(self.raw_features(radar_data))
        # add more features
        return features



    def raw_features(self, recording: np.ndarray) -> dict:
        #pass
        #  Framedifferences - Feature
        #  Differenz der einzelnen Frames

        frame_diffs = []
        num_frames = recording.shape[0]

        for i in range(num_frames - 1):
            frame0 = recording[i]
            frame1 = recording[i + 1]

            diff = np.abs(frame1 - frame0)
            frame_diffs.append(float(diff.mean()))

        framediff = np.array(frame_diffs)

        # Mittelwert aller Framediffs
        mean_diff = np.mean(framediff)

        # Wie lange ist Bewegung aktiv
        limit = 0.0015
        active_frames = np.sum(framediff > limit)

        # Standardabweichung der Differenzen
        std_diff = np.std(framediff)

        # Aktivität in Prozent
        active_ratio = active_frames / len(framediff)

        # Zeitstruktur
        half = len(framediff) // 2

        # erste / zweite hälfte
        half_ratio = float(np.mean(framediff[:half]) / (np.mean(framediff[half:]) + 1e-9))

        third = len(framediff) // 3

        # wo beginnt Bewegung?
        energy_start = float(np.sum(framediff[:third] ** 2))

        # wo ist Höhepunkt?
        energy_mid = float(np.sum(framediff[third:2 * third] ** 2))

        # Wie endet Bewegung?
        energy_end = float(np.sum(framediff[2 * third:] ** 2))

        # wie gleichmäßig ist die Energie verteilt
        energy_balance = float(np.std([energy_start, energy_mid, energy_end]))

        # steigt oder fällt Bewegung über Zeit
        trend = float(np.polyfit(np.arange(len(framediff)), framediff, 1)[0])

        # Peaks
        peaks, props = find_peaks(framediff, height=limit, distance=5)

        # Anzahl Peaks über Schwelle
        num_peaks = len(peaks)

        peak_heights = props["peak_heights"] if len(peaks) > 0 else np.array([0.0])

        # höchster peak: wie stark ist die stärkste bewegung
        dominant_peak = float(np.max(peak_heights))

        # wie viel Energie steckt in echten Bewegungsframes
        energy_active = float(np.sum(framediff[framediff > limit] ** 2))

        # Glattheit
        smoothed = np.convolve(framediff, np.ones(5) / 5, mode='valid')

        # mittlere Änderung des geglätteten Signals
        roughness = float(np.mean(np.abs(np.diff(smoothed))))

        # Antennen Asymmetrie
        # 3 Antennen mir unterschiedlichen positionen

        # durschnittliche Signalstärke pro Frame in jeder Antenne
        ant1 = np.abs(recording[:, 0]).mean(axis=(1, 2))
        ant2 = np.abs(recording[:, 1]).mean(axis=(1, 2))
        ant3 = np.abs(recording[:, 2]).mean(axis=(1, 2))

        # Unterschiedliche Bewegungswarnehmung pro antenne
        ant_asym_12 = float(np.mean(np.abs(ant1 - ant2)))
        ant_asym_13 = float(np.mean(np.abs(ant1 - ant3)))
        ant_asym_23 = float(np.mean(np.abs(ant2 - ant3)))

        # Gesamte Asymmetrie
        ant_asym_total = float(ant_asym_12 + ant_asym_13 + ant_asym_23)

        # Korrelationen zwischen den 3 Antennen

        corr_12 = float(np.corrcoef(ant1, ant2)[0, 1])
        corr_13 = float(np.corrcoef(ant1, ant3)[0, 1])
        corr_23 = float(np.corrcoef(ant2, ant3)[0, 1])
        mean_corr = float(np.mean([corr_12, corr_13, corr_23]))

        # Energieverteilung aller Frequenzen

        signal_mean = recording.mean(axis=(1, 2, 3))

        fft_mag = np.abs(np.fft.fft(signal_mean))

        fft_mag = fft_mag / (fft_mag.sum() + 1e-9)

        # Entropie berechnen
        spec_entropy = float(scipy_entropy(fft_mag + 1e-9))
        fd_norm = framediff / (framediff.sum() + 1e-9)
        fd_entropy = float(scipy_entropy(fd_norm + 1e-9))

        features = {
            "mean_diff": mean_diff,
            "active_frames": active_frames,
            "std_diff": std_diff,
            "active_ratio": active_ratio,
            "half_ratio": half_ratio,
            "energy_start": energy_start,
            "energy_mid": energy_mid,
            "energy_end": energy_end,
            "energy_balance": energy_balance,
            "trend": trend,
            "num_peaks": num_peaks,
            "dominant_peak": dominant_peak,
            "energy_active": energy_active,
            "roughness": roughness,
            "ant_asym_12": ant_asym_12,
            "ant_asym_13": ant_asym_13,
            "ant_asym_23": ant_asym_23,
            "ant_asym_total": ant_asym_total,
            "corr_12": corr_12,
            "corr_13": corr_13,
            "corr_23": corr_23,
            "mean_corr": mean_corr,
            "spec_entropy": spec_entropy,
            "fd_entropy": fd_entropy,
        }

        return {key: float(np.nan_to_num(value)) for key, value in features.items()}


