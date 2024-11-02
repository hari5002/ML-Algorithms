import torch.nn as nn

class MultiLabelCNN(nn.Module):
    def __init__(self, num_conv_layers, filters_per_layer, num_fc_layers, neurons_per_layer, output_layer_size, dropout_rate):
        super(MultiLabelCNN, self).__init__()
        self.output_layer_size = output_layer_size

        if len(filters_per_layer) != num_conv_layers:
            raise ValueError(f"Expected {num_conv_layers} Convolutional Layers, but got {len(filters_per_layer)} elements.")

        self.conv_layers = nn.ModuleList()
        in_channels = 1
        current_size = 64
        for out_channels in filters_per_layer:
            self.conv_layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1))
            self.conv_layers.append(nn.ReLU())
            self.conv_layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            current_size = current_size // 2
            in_channels = out_channels  

        self.flattened_size = filters_per_layer[-1] * current_size * current_size

        self.num_fc_layers = num_fc_layers
        self.neurons_per_layer = neurons_per_layer

        if len(neurons_per_layer) != num_fc_layers:
            raise ValueError(f"Expected {num_fc_layers} FC layers, but got {len(neurons_per_layer)} elements.")
        
        self.dropout_rate = dropout_rate
        
        layers = []
        in_size = self.flattened_size

        for i in range(num_fc_layers):
            layers.append(nn.Linear(in_size, neurons_per_layer[i]))
            layers.append(nn.ReLU())  
            layers.append(nn.Dropout(self.dropout_rate))
            in_size = neurons_per_layer[i]

      
        layers.append(nn.Linear(in_size, output_layer_size))
        layers.append(nn.Sigmoid())

        self.fc_layers = nn.Sequential(*layers)

    def forward(self, x):
        for layer in self.conv_layers:
            x = layer(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x                                                