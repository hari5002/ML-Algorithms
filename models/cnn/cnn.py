import torch.nn as nn

class CNN(nn.Module):
    def __init__(self, task, num_conv_layers, filters_per_layer, num_fc_layers, neurons_per_layer, dropout_rate, output_layer_size=None):
        super(CNN, self).__init__()
        self.task = task
        if task == 'regression':
            self.output_layer_size = 1
        elif task == 'classification':
            if output_layer_size is None or output_layer_size < 1:
                raise ValueError("Output Layer size must be specified and greater than 0 for Classification tasks.")
            self.output_layer_size = output_layer_size

        if len(filters_per_layer) != num_conv_layers:
            raise ValueError(f"Expected {num_conv_layers} Convolutional Layers, but got {len(filters_per_layer)} elements.")

        self.conv_layers = nn.ModuleList()
        in_channels = 1                 # Assuming Image is Grayscale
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
        
        fc_layers = []
        in_size = self.flattened_size

        for i in range(num_fc_layers):
            fc_layers.append(nn.Linear(in_size, neurons_per_layer[i]))
            fc_layers.append(nn.ReLU())  
            fc_layers.append(nn.Dropout(self.dropout_rate))
            in_size = neurons_per_layer[i]

        fc_layers.append(nn.Linear(in_size, output_layer_size))

        self.fc_layers = nn.Sequential(*fc_layers)

    def forward(self, x):
        self.feature_maps = []
        for layer in self.conv_layers:
            x = layer(x)
            if isinstance(layer, nn.Conv2d):
                self.feature_maps.append(x.detach())
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x                                                