"""Classification and semantic-segmentation loops for point clouds."""
import torch


def train_one_epoch(model, loader, optimizer, device, task='classification', grad_clip=None):
    model.train(); total = correct = count = 0
    criterion = torch.nn.CrossEntropyLoss()
    for points, labels in loader:
        points, labels = points.to(device).float(), labels.to(device)
        logits = model(points)
        loss = criterion(logits.transpose(1, 2), labels) if task == 'segmentation' else criterion(logits, labels)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        if grad_clip is not None: torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += loss.item() * points.shape[0]
        correct += (logits.argmax(-1) == labels).sum().item(); count += labels.numel()
    return {'loss': total / len(loader.dataset), 'accuracy': correct / count}


@torch.no_grad()
def evaluate(model, loader, device, task='classification'):
    model.eval(); total = correct = count = 0
    criterion = torch.nn.CrossEntropyLoss()
    for points, labels in loader:
        points, labels = points.to(device).float(), labels.to(device)
        logits = model(points)
        loss = criterion(logits.transpose(1, 2), labels) if task == 'segmentation' else criterion(logits, labels)
        total += loss.item() * points.shape[0]
        correct += (logits.argmax(-1) == labels).sum().item(); count += labels.numel()
    return {'loss': total / len(loader.dataset), 'accuracy': correct / count}
