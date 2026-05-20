import streamlit as st
import numpy as np
from music21 import stream, note, midi
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Title
st.title("AI Music Generator")

# Dummy note data
notes = [60, 62, 64, 65, 67, 69, 71]

# Prepare training data
X = []
y = []

sequence_length = 3

for i in range(len(notes) - sequence_length):

    seq_in = notes[i:i + sequence_length]

    seq_out = notes[i + sequence_length]

    X.append(seq_in)

    y.append(seq_out)

X = np.reshape(
    X,
    (len(X), sequence_length, 1)
)

X = X / 127.0

y = np.array(y)

# Build model
model = Sequential()

model.add(
    LSTM(
        128,
        input_shape=(X.shape[1], X.shape[2])
    )
)

model.add(Dense(64, activation='relu'))

model.add(Dense(128, activation='softmax'))

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam'
)

# Train model
model.fit(X, y, epochs=20, verbose=0)

st.success("Model Trained Successfully!")

# Generate music
if st.button("Generate Music"):

    pattern = X[0]

    prediction_input = np.reshape(
        pattern,
        (1, sequence_length, 1)
    )

    prediction = model.predict(
        prediction_input,
        verbose=0
    )

    index = np.argmax(prediction)

    generated_notes = [
        60,
        62,
        64,
        index
    ]

    # Create MIDI stream
    output_notes = []

    for pattern in generated_notes:

        new_note = note.Note(pattern)

        new_note.offset = len(output_notes)

        output_notes.append(new_note)

    midi_stream = stream.Stream(output_notes)

    # Save MIDI file
    midi_stream.write(
        'midi',
        fp='generated_music.mid'
    )

    st.success("Music Generated!")

    st.write(
        "MIDI file saved as generated_music.mid"
    )