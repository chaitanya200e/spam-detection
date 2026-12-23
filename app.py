import re                                    # finds words
import streamlit as st                       # web app
import torch                                 # PyTorch
from torch import nn                         # layers
from torch.nn.utils.rnn import pack_padded_sequence   # skips padding

class SpamRNN(nn.Module):                    # must match the Colab model
    def __init__(self, vocab_size):          # create layers
        super().__init__()                   # set up PyTorch parts
        self.embedding = nn.Embedding(vocab_size, 64, padding_idx=0)   # word values
        self.lstm = nn.LSTM(64, 64, batch_first=True, bidirectional=True)   # RNN
        self.fc = nn.Sequential(             # final layers
            nn.Dropout(0.5), nn.Linear(128, 32), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(32, 1))

    def forward(self, x):                    # data flow
        lengths = (x != 0).sum(1).cpu()      # real lengths
        packed = pack_padded_sequence(       # skip padding
            self.embedding(x), lengths, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)        # final states
        return self.fc(torch.cat((h[0], h[1]), 1)).squeeze(1)   # score

@st.cache_resource                           # load only once
def load_model():
    ck = torch.load("spam_rnn.pt", map_location="cpu")    # open file
    model = SpamRNN(len(ck["vocab"]))        # rebuild model
    model.load_state_dict(ck["model_state"]) # load weights
    model.eval()                             # prediction mode
    return model, ck["vocab"], ck["max_len"] # model and vocabulary

model, vocab, max_len = load_model()         # get them

st.title("Spam Detector")                    # page title
msg = st.text_area("Enter a message")        # input box

if st.button("Check") and msg.strip():       # when clicked with text
    words = re.findall(r"[a-z0-9']+", msg.lower())        # split into words
    ids = [vocab.get(w, 1) for w in words][:max_len] or [1]   # words to numbers
    with torch.no_grad():                    # no learning
        p = torch.sigmoid(model(torch.tensor([ids]))).item()  # spam score 0 to 1
    if p > 0.5:                              # likely spam
        st.error(f"SPAM (score {p:.3f})")
    else:                                    # likely normal
        st.success(f"HAM (score {p:.3f})")