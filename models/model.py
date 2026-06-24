from torch import nn
from transformers import AutoModelForImageClassification, AutoImageProcessor


from .cait import CaiTWrapper


def get_model_with_preprocessor(model_name, device="cpu"):
    if "cait" in model_name:
        # cait uses vit defaults
        preprocessor = AutoImageProcessor.from_pretrained(
            "google/vit-base-patch16-224-in21k"
        )
        model = CaiTWrapper()
    else:
        preprocessor = AutoImageProcessor.from_pretrained(model_name)
        model = AutoModelForImageClassification.from_pretrained(model_name)
        
        # Replace classifier with single-output linear layer
        if hasattr(model, "classifier"):
            classifier = model.classifier
            if isinstance(classifier, nn.Linear):
                in_features = classifier.in_features
                model.classifier = nn.Linear(in_features, 1)
            elif isinstance(classifier, nn.Sequential):
                in_features = None
                for layer in reversed(classifier):
                    if isinstance(layer, nn.Linear):
                        in_features = layer.in_features
                        break
                if in_features is None:
                    in_features = getattr(model.config, "hidden_size", 768)
                model.classifier = nn.Sequential(
                    nn.Flatten(start_dim=1, end_dim=-1),
                    nn.Linear(in_features, 1)
                )
        elif hasattr(model, "head"):
            head = model.head
            if isinstance(head, nn.Linear):
                in_features = head.in_features
                model.head = nn.Linear(in_features, 1)
            model.classifier = model.head
            
    # set backbone for freezing
    if hasattr(model, "vit"):
        model.backbone = model.vit
    elif hasattr(model, "beit"):
        model.backbone = model.beit
    elif hasattr(model, "swin"):
        model.backbone = model.swin
    elif hasattr(model, "resnet"):
        model.backbone = model.resnet
        
    model = model.to(device)
    return model, preprocessor
