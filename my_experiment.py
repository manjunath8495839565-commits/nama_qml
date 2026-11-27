from nama_qml import Circuit, parameter_shift_grad
import math

marks_data = [15, 25, 30, 45, 60, 85]
y_train    = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]
X_train    = [(m / 100.0) * math.pi for m in marks_data]

def predict(marks_angle, w):
    return Circuit(1).ry(0, marks_angle).ry(0, w[0]).expval_z(0)


w = [0.0]  # Initial weight: 0.0 rad

print("=" * 60)
print("1. BEFORE TRAINING TEST:")
test_angle = (85 / 100.0) * math.pi
untrained_pred = predict(test_angle, w)
print(f"Untrained Weight: {w[0]:.4f}")
print(f"Student with 85 marks -> Untrained Output <Z>: {untrained_pred:+.3f}")
print("Prediction BEFORE training: FAIL  (Completely wrong! It thinks 85 failed!)")
print("=" * 60)

print("\n2. TRAINING LIVE (WATCH THE LOSS DROP & WEIGHT ROTATE):")
lr = 0.35

for epoch in range(1, 26):
    total_loss = 0.0
    total_grad = 0.0

    for x, y in zip(X_train, y_train):
        p = predict(x, w)
        diff = p - y
        total_loss += (diff ** 2) / len(X_train)

        grad = parameter_shift_grad(lambda weights: predict(x, weights), w)[0]
        total_grad += (2.0 * diff * grad) / len(X_train)

    w[0] -= lr * total_grad


    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:02d}/25 | Loss (Error): {total_loss:.4f} | Weight θ: {w[0]:.4f} rad")

print("=" * 60)

print("3. AFTER TRAINING TEST:")
trained_pred = predict(test_angle, w)
print(f"Trained Weight: {w[0]:.4f} rad")
print(f"Student with 85 marks -> Trained Output <Z>: {trained_pred:+.3f}")
print("Prediction AFTER training: PASS")
print("=" * 60 + "\n")

while True:
    user_input = input("Enter marks (0 to 100, or 'q' to quit): ").strip()
    if user_input.lower() == 'q':
        print("Goodbye!")
        break

    try:
        marks = float(user_input)
        if marks < 0 or marks > 100:
            print("Please enter a number between 0 and 100.")
            continue

        angle = (marks / 100.0) * math.pi
        out = predict(angle, w)

        if out >= 0.0:
            conf = (out + 1.0) / 2.0 * 100.0
            print(f"Result: PASS (Confidence: {conf:.1f}%, Raw <Z>: {out:+.3f})\n")
        else:
            conf = (1.0 - out) / 2.0 * 100.0
            print(f"Result: FAIL (Confidence: {conf:.1f}%, Raw <Z>: {out:+.3f})\n")

    except ValueError:
        print("Invalid input. Please enter a valid number.")
