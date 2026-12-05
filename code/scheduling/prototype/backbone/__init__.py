"""The frozen backbone: the released DMOSpeech 2 networks, used without retraining (Chapter 3, "System Architecture").

    loader.py               loads the released checkpoints read-only from code/vendor/dmospeech2/src
    duration_predictor.py   Duration predictor    sets the number of frames to generate
    conditioning.py         prompt and text preparation, initial noise x_{t_0} (input side of every network)
    teacher.py              Teacher (F5-TTS)      guided Euler steps and the endpoint estimate x_hat_1(t_k)
    student.py              Student (DMOSpeech 2) draft s_0 from noise, and the finishing steps from the payload
    vocoder.py              Vocoder (Vocos)       mel-spectrogram to waveform

Each function takes `tts`, the loaded DMOInference object that holds all four networks, and `ctx`, the prepared
inputs of one utterance. These modules need PyTorch; the router and calibrator do not.
"""
