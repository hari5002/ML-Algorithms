import torch.nn as nn

class CNNAutoEncoder(nn.Module):
    def __init__(self, num_conv_layers, filters_per_layer, kernel_size, latent_dim):
        super(CNNAutoEncoder, self).__init__()
        if len(filters_per_layer) != num_conv_layers:
            raise ValueError(f"Configuration Error: Expected {num_conv_layers} Convolutional Layers, but got {len(filters_per_layer)} filters.")
        
        self.num_conv_layers = num_conv_layers
        self.filters_per_layer = filters_per_layer
        self.kernel_size = kernel_size
        self.latent_dim = latent_dim
        self.after_pool_sizes = []
        current_size = 28
        
        encoder_layers = []
        in_channels = 1
        for out_channels in filters_per_layer:
            encoder_layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=self.kernel_size, stride=1, padding=self.kernel_size // 2))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            current_size = current_size // 2
            self.after_pool_sizes.append(current_size)
            in_channels = out_channels

        self.encoder = nn.Sequential(*encoder_layers)
        self.flattened_size = filters_per_layer[-1] * self.after_pool_sizes[-1] * self.after_pool_sizes[-1]

        to_latent_layers = []
        to_latent_layers.append(nn.Linear(self.flattened_size, latent_dim))

        self.toLatent = nn.Sequential(*to_latent_layers)

        from_latent_layers = []
        from_latent_layers.append(nn.Linear(latent_dim, self.flattened_size))

        self.fromLatent = nn.Sequential(*from_latent_layers)

        decoder_layers = []
        for out_channels, size in zip(reversed(filters_per_layer[:-1]), reversed(self.after_pool_sizes[:-1])):
            if size % 2 != 0:
                padding = 1
            else:
                padding = 0
            decoder_layers.append(nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, output_padding=padding))
            decoder_layers.append(nn.ReLU())
            in_channels = out_channels

        decoder_layers.append(nn.ConvTranspose2d(in_channels, 1, kernel_size=2, stride=2))
        decoder_layers.append(nn.Sigmoid())

        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x):
        x = self.encoder(x)
        x = x.view(-1, self.flattened_size)
        return self.toLatent(x)

    def decode(self, z):
        x = self.fromLatent(z)
        x = x.view(-1, self.filters_per_layer[-1], self.after_pool_sizes[-1], self.after_pool_sizes[-1])
        return self.decoder(x) 

    def forward(self, x):
        latent = self.encode(x)
        reconstructed = self.decode(latent)
        return reconstructed