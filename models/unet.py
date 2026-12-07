import torch
import torch.nn as nn
import torch.nn.functional as F

class UNetSeeInDark(nn.Module):
    """
    Single-branch UNet that now supports multi-frame (stacked-channel) input/output.
    - in_nc/out_nc can be 1, 3, or 5 to align with dataset configs.
    - Optional pretrained_path expects a 1-in/1-out checkpoint and adapts shapes when needed.
    """

    def __init__(self, in_nc=1, out_nc=1, nf=32, pretrained_path=None):
        super().__init__()
        self.in_nc = in_nc
        self.out_nc = out_nc
        self.pretrained_path = pretrained_path

        self.conv1_1 = nn.Conv2d(in_nc, nf, kernel_size=3, stride=1, padding=1)
        self.conv1_2 = nn.Conv2d(nf, nf, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2)

        self.conv2_1 = nn.Conv2d(nf, nf * 2, kernel_size=3, stride=1, padding=1)
        self.conv2_2 = nn.Conv2d(nf * 2, nf * 2, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2)

        self.conv3_1 = nn.Conv2d(nf * 2, nf * 4, kernel_size=3, stride=1, padding=1)
        self.conv3_2 = nn.Conv2d(nf * 4, nf * 4, kernel_size=3, stride=1, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2)

        self.conv4_1 = nn.Conv2d(nf * 4, nf * 8, kernel_size=3, stride=1, padding=1)
        self.conv4_2 = nn.Conv2d(nf * 8, nf * 8, kernel_size=3, stride=1, padding=1)
        self.pool4 = nn.MaxPool2d(kernel_size=2)

        self.conv5_1 = nn.Conv2d(nf * 8, nf * 16, kernel_size=3, stride=1, padding=1)
        self.conv5_2 = nn.Conv2d(nf * 16, nf * 16, kernel_size=3, stride=1, padding=1)

        self.upv6 = nn.ConvTranspose2d(nf * 16, nf * 8, 2, stride=2)
        self.conv6_1 = nn.Conv2d(nf * 16, nf * 8, kernel_size=3, stride=1, padding=1)
        self.conv6_2 = nn.Conv2d(nf * 8, nf * 8, kernel_size=3, stride=1, padding=1)

        self.upv7 = nn.ConvTranspose2d(nf * 8, nf * 4, 2, stride=2)
        self.conv7_1 = nn.Conv2d(nf * 8, nf * 4, kernel_size=3, stride=1, padding=1)
        self.conv7_2 = nn.Conv2d(nf * 4, nf * 4, kernel_size=3, stride=1, padding=1)

        self.upv8 = nn.ConvTranspose2d(nf * 4, nf * 2, 2, stride=2)
        self.conv8_1 = nn.Conv2d(nf * 4, nf * 2, kernel_size=3, stride=1, padding=1)
        self.conv8_2 = nn.Conv2d(nf * 2, nf * 2, kernel_size=3, stride=1, padding=1)

        self.upv9 = nn.ConvTranspose2d(nf * 2, nf, 2, stride=2)
        self.conv9_1 = nn.Conv2d(nf * 2, nf, kernel_size=3, stride=1, padding=1)
        self.conv9_2 = nn.Conv2d(nf, nf, kernel_size=3, stride=1, padding=1)

        self.conv10_1 = nn.Conv2d(nf, out_nc, kernel_size=1, stride=1)
        self.relu = nn.LeakyReLU(0.2, inplace=True)

        # 初始化权重；如提供预训练权重会自动做形状适配
        self._initialize_weights()

    def check_img_size(self, x, ds_scale=16):
        mod_pad_h, mod_pad_w = ds_scale - x.shape[2] % ds_scale, ds_scale - x.shape[3] % ds_scale
        return F.pad(x, (0, mod_pad_w, 0, mod_pad_h))

    def forward(self, x):
        h, w = x.shape[2:]
        x = self.check_img_size(x)

        conv1 = self.relu(self.conv1_1(x))
        conv1 = self.relu(self.conv1_2(conv1))
        pool1 = self.pool1(conv1)

        conv2 = self.relu(self.conv2_1(pool1))
        conv2 = self.relu(self.conv2_2(conv2))
        pool2 = self.pool1(conv2)

        conv3 = self.relu(self.conv3_1(pool2))
        conv3 = self.relu(self.conv3_2(conv3))
        pool3 = self.pool1(conv3)

        conv4 = self.relu(self.conv4_1(pool3))
        conv4 = self.relu(self.conv4_2(conv4))
        pool4 = self.pool1(conv4)

        conv5 = self.relu(self.conv5_1(pool4))
        conv5 = self.relu(self.conv5_2(conv5))

        up6 = self.upv6(conv5)
        up6 = torch.cat([up6, conv4], 1)
        conv6 = self.relu(self.conv6_1(up6))
        conv6 = self.relu(self.conv6_2(conv6))

        up7 = self.upv7(conv6)
        up7 = torch.cat([up7, conv3], 1)
        conv7 = self.relu(self.conv7_1(up7))
        conv7 = self.relu(self.conv7_2(conv7))

        up8 = self.upv8(conv7)
        up8 = torch.cat([up8, conv2], 1)
        conv8 = self.relu(self.conv8_1(up8))
        conv8 = self.relu(self.conv8_2(conv8))

        up9 = self.upv9(conv8)
        up9 = torch.cat([up9, conv1], 1)
        conv9 = self.relu(self.conv9_1(up9))
        conv9 = self.relu(self.conv9_2(conv9))

        out = self.conv10_1(conv9)
        return out[:, :, :h, :w]
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.normal_(m.bias, 0.0, 0.02)

        if self.pretrained_path is not None:
            self._load_pretrained_weights(self.pretrained_path)

    def _load_pretrained_weights(self, pretrained_path):
        """Load 1ch->1ch pretrained weights and adapt to multi-channel inputs/outputs."""
        print(f"Loading pretrained weights from {pretrained_path}")

        checkpoint = torch.load(pretrained_path, map_location='cpu')
        pretrained_dict = checkpoint.get('model', checkpoint)
        model_dict = self.state_dict()

        # Adapt first conv weights if channel count differs
        first_conv_key = 'conv1_1.weight'
        if first_conv_key in pretrained_dict:
            pre_w = pretrained_dict[first_conv_key]  # [out, 1, k, k]
            cur_w = model_dict[first_conv_key]       # [out, in_nc, k, k]
            if pre_w.shape != cur_w.shape:
                adapted = torch.zeros_like(cur_w)
                mid = cur_w.shape[1] // 2
                adapted[:, mid:mid+1, :, :] = pre_w
                # small noise for remaining channels to break symmetry, keep center intact
                noise = torch.randn_like(adapted) * 0.001
                noise[:, mid:mid+1, :, :] = 0.0
                adapted = adapted + noise
                pretrained_dict[first_conv_key] = adapted
                print(f"Adapted first conv: {pre_w.shape} -> {adapted.shape}")

        # Adapt last conv weights/bias if out channels differ
        last_conv_w_key = 'conv10_1.weight'
        last_conv_b_key = 'conv10_1.bias'
        if last_conv_w_key in pretrained_dict:
            pre_w = pretrained_dict[last_conv_w_key]  # [1, nf, 1, 1]
            cur_w = model_dict[last_conv_w_key]       # [out_nc, nf, 1, 1]
            if pre_w.shape != cur_w.shape:
                adapted = pre_w.repeat(cur_w.shape[0], 1, 1, 1)
                pretrained_dict[last_conv_w_key] = adapted
                print(f"Adapted last conv weight: {pre_w.shape} -> {adapted.shape}")
        if last_conv_b_key in pretrained_dict:
            pre_b = pretrained_dict[last_conv_b_key]  # [1]
            cur_b = model_dict[last_conv_b_key]       # [out_nc]
            if pre_b.shape != cur_b.shape:
                adapted_b = pre_b.repeat(cur_b.shape[0])
                pretrained_dict[last_conv_b_key] = adapted_b
                print(f"Adapted last conv bias: {pre_b.shape} -> {adapted_b.shape}")

        # Filter compatible keys
        filtered = {k: v for k, v in pretrained_dict.items() if k in model_dict and model_dict[k].shape == v.shape}
        loaded_layers = len(filtered)
        model_dict.update(filtered)
        self.load_state_dict(model_dict)
        print(f"Successfully loaded {loaded_layers}/{len(model_dict)} layers from pretrained model")


def load_weights(model, checkpoint):
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict({
        key[7:] if key.startswith("module.") else key: value
        for key, value in state.items()
    })
