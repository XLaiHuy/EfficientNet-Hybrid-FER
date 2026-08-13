import torch
import torch.nn as nn


class CustomLSTMCell(nn.Module):
    """
    Custom 4-Gate LSTM Cell with explicit gate control:
    - Forget Gate: f_t = sigmoid(W_f * [x_t, h_{t-1}] + b_f)
    - Input Gate:  i_t = sigmoid(W_i * [x_t, h_{t-1}] + b_i)
    - Candidate:   c~_t = tanh(W_c * [x_t, h_{t-1}] + b_c)
    - Cell State:  c_t = f_t * c_{t-1} + i_t * c~_t
    - Output Gate: o_t = sigmoid(W_o * [x_t, h_{t-1}] + b_o)
    - Hidden:      h_t = o_t * tanh(c_t)
    """
    def __init__(self, input_size: int, hidden_size: int):
        super(CustomLSTMCell, self).__init__()
        self.hidden_size = hidden_size
        self.forget_gate = nn.Linear(input_size + hidden_size, hidden_size)
        self.input_gate = nn.Linear(input_size + hidden_size, hidden_size)
        self.output_gate = nn.Linear(input_size + hidden_size, hidden_size)
        self.cell_gate = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, hidden: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        h_prev, c_prev = hidden
        combined = torch.cat((x, h_prev), dim=1)
        
        f_t = torch.sigmoid(self.forget_gate(combined))
        i_t = torch.sigmoid(self.input_gate(combined))
        o_t = torch.sigmoid(self.output_gate(combined))
        c_tilde = torch.tanh(self.cell_gate(combined))
        
        c_t = f_t * c_prev + i_t * c_tilde
        h_t = o_t * torch.tanh(c_t)
        return h_t, c_t
