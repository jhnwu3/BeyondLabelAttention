
from dict_att import DicAttnModule

def test_case1():
    import torch
    from sklearn.model_selection import train_test_split

   # Generate synthetic data
    dict_size = 100
    input_dim = 500
    num_samples = 1000
    sparsity = 0.8

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # D = torch.randn(input_dim, dict_size).to(device)
    # Phi_true = torch.zeros(num_samples, dict_size).to(device)
    # Phi_true.bernoulli_(1 - sparsity).to(device)
    # X = torch.matmul(Phi_true, D.t()).to(device)

    # print(X.shape)
    # Create a fixed dictionary matrix
    D = torch.eye(dict_size, input_dim).to(device)

    # Create fixed sparse coefficients
    Phi_true = torch.zeros(num_samples, dict_size).to(device)
    Phi_true[:, :int((1 - sparsity) * dict_size)] = 1.0

    # Generate the synthetic input signals
    X = torch.matmul(Phi_true, D).to(device)

    print(X.shape)

    # Split the data into train and validation sets
    X_train, X_val, Phi_true_train, Phi_true_val = train_test_split(X, Phi_true, test_size=0.2)

    # Define the range of values for l1_coeff and l2_coeff
    l1_range = [0.01, 0.1, 1.0, 10.0, 20.0]
    l2_range = [0.01, 0.1, 1.0, 10.0, 20.0]


    
    best_loss = float('inf')
    best_l1 = None
    best_l2 = None
    best_model = None

    for l1 in l1_range:
        for l2 in l2_range:
            model = DicAttnModule(input_dim, dict_size, l1_coeff=l1, l2_coeff=l2).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            dict_attn_loss = torch.nn.MSELoss()

            # Train the model
            num_epochs = 1000
            for epoch in range(num_epochs):
                optimizer.zero_grad()
                X_train_reshaped = X_train.unsqueeze(1)  # Add a singleton dimension for sequence length
                out, sparse_loss = model(X_train_reshaped)
                reconstruction_loss = dict_attn_loss(X_train_reshaped, out)

                # Calculate the harmonic mean of reconstruction loss and sparse loss
                harmonic_mean_loss = 2 * (reconstruction_loss * sparse_loss) / (reconstruction_loss + sparse_loss)

                harmonic_mean_loss.backward()
                if epoch % 100 == 0:
                    print(f"Epoch: {epoch}, Mean Loss: {harmonic_mean_loss.item()}")
                    print(f"Reconstruction Loss: {reconstruction_loss.item()}, Sparse Loss: {sparse_loss.item()}")
                optimizer.step()

            # Evaluate on the validation set
            with torch.no_grad():
                X_val_reshaped = X_val.unsqueeze(1)  # Add a singleton dimension for sequence length
                Phi_learned_val, _ = model.sparse_coding(X_val_reshaped, model.dictionary)
                Phi_learned_val = Phi_learned_val.squeeze(1)  # Remove the singleton dimension
                val_loss = torch.mean((Phi_learned_val - Phi_true_val) ** 2)

                if val_loss < best_loss:
                    best_loss = val_loss
                    print("Validation Loss:", val_loss.item())
                    best_l1 = l1
                    best_l2 = l2
                    best_model = model

    print(f"Best hyperparameters: l1_coeff={best_l1}, l2_coeff={best_l2}")
    print(f"Best validation loss: {best_loss}")

    # Evaluate the best model on the test set
    with torch.no_grad():
        X_test_reshaped = X_val.unsqueeze(1)  # Add a singleton dimension for sequence length
        Phi_learned_test, _ = best_model.sparse_coding(X_test_reshaped, best_model.dictionary)
        Phi_learned_test = Phi_learned_test.squeeze(1)  # Remove the singleton dimension

        mse = torch.mean((Phi_learned_test - Phi_true_val) ** 2)
        cosine_sim = torch.mean(torch.cosine_similarity(Phi_learned_test, Phi_true_val, dim=1))
        print(f"MSE between learned and true sparse representations: {mse.item()}")
        print(f"Cosine similarity between learned and true sparse representations: {cosine_sim.item()}")

        X_reconstructed = torch.matmul(Phi_learned_test, best_model.dictionary.get_dictionary_matrix())
        mse_recon = torch.mean((X_reconstructed - X_val) ** 2)
        print(f"MSE between reconstructed and original input: {mse_recon.item()}")