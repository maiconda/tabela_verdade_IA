import numpy as np
import matplotlib.pyplot as plt

# Definir as tabelas verdade para AND, OR e XOR
def get_logic_gate_data(gate_type):
    """Retorna os dados de entrada e saída para cada porta lógica"""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    
    if gate_type == 'AND':
        y = np.array([0, 0, 0, 1])
    elif gate_type == 'OR':
        y = np.array([0, 1, 1, 1])
    elif gate_type == 'XOR':
        y = np.array([0, 1, 1, 0])
    
    return X, y

class Perceptron:
    """Implementação do Perceptron"""
    def __init__(self, learning_rate=0.1, n_iterations=10):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.errors_history = []
        
    def fit(self, X, y):
        """Treina o Perceptron"""
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        for iteration in range(self.n_iterations):
            errors = 0
            for idx, x_i in enumerate(X):
                # Predição
                linear_output = np.dot(x_i, self.weights) + self.bias
                y_predicted = 1 if linear_output >= 0 else 0
                
                # Atualização dos pesos
                update = self.learning_rate * (y[idx] - y_predicted)
                self.weights += update * x_i
                self.bias += update
                
                # Contar erros
                if y[idx] != y_predicted:
                    errors += 1
            
            self.errors_history.append(errors)
        
        return self
    
    def predict(self, X):
        """Faz predições"""
        linear_output = np.dot(X, self.weights) + self.bias
        return np.where(linear_output >= 0, 1, 0)

class Adaline:
    """Implementação do Adaline"""
    def __init__(self, learning_rate=0.01, n_iterations=10):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.mse_history = []
        
    def fit(self, X, y):
        """Treina o Adaline"""
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        for iteration in range(self.n_iterations):
            # Predição (saída linear)
            linear_output = np.dot(X, self.weights) + self.bias
            
            # Cálculo do erro
            errors = y - linear_output
            
            # Atualização dos pesos usando gradiente descendente
            self.weights += self.learning_rate * np.dot(X.T, errors)
            self.bias += self.learning_rate * np.sum(errors)
            
            # Calcular MSE
            mse = np.mean(errors ** 2)
            self.mse_history.append(mse)
        
        return self
    
    def predict(self, X):
        """Faz predições"""
        linear_output = np.dot(X, self.weights) + self.bias
        return np.where(linear_output >= 0.5, 1, 0)

# Treinar e avaliar cada porta lógica
gates = ['AND', 'OR', 'XOR']

print("=" * 80)
print("CLASSIFICAÇÃO DE PORTAS LÓGICAS COM PERCEPTRON E ADALINE")
print("=" * 80)

for gate in gates:
    print(f"\n{'=' * 80}")
    print(f"PORTA LÓGICA: {gate}")
    print(f"{'=' * 80}")
    
    X, y = get_logic_gate_data(gate)
    
    # Tabela verdade
    print(f"\nTabela Verdade - {gate}:")
    print("-" * 30)
    print("A\tB\tSaída")
    print("-" * 30)
    for i in range(len(X)):
        print(f"{X[i][0]}\t{X[i][1]}\t{y[i]}")
    
    # Perceptron
    print(f"\n--- PERCEPTRON ---")
    perceptron = Perceptron(learning_rate=0.1, n_iterations=10)
    perceptron.fit(X, y)
    perceptron_predictions = perceptron.predict(X)
    perceptron_accuracy = np.mean(perceptron_predictions == y) * 100
    
    print(f"Pesos finais: {perceptron.weights}")
    print(f"Bias final: {perceptron.bias}")
    print(f"Predições: {perceptron_predictions}")
    print(f"Acurácia: {perceptron_accuracy:.2f}%")
    print(f"Histórico de erros: {perceptron.errors_history}")
    
    # Adaline
    print(f"\n--- ADALINE ---")
    adaline = Adaline(learning_rate=0.01, n_iterations=10)
    adaline.fit(X, y)
    adaline_predictions = adaline.predict(X)
    adaline_accuracy = np.mean(adaline_predictions == y) * 100
    
    print(f"Pesos finais: {adaline.weights}")
    print(f"Bias final: {adaline.bias}")
    print(f"Predições: {adaline_predictions}")
    print(f"Acurácia: {adaline_accuracy:.2f}%")
    print(f"Histórico de MSE: {[f'{mse:.4f}' for mse in adaline.mse_history]}")
    
    # Criar gráficos
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Porta Lógica {gate} - Erro de Treinamento', fontsize=16, fontweight='bold')
    
    # Gráfico Perceptron
    axes[0].plot(range(1, len(perceptron.errors_history) + 1), 
                 perceptron.errors_history, 
                 marker='o', 
                 color='blue', 
                 linewidth=2,
                 markersize=8)
    axes[0].set_xlabel('Iteração', fontsize=12)
    axes[0].set_ylabel('Número de Erros', fontsize=12)
    axes[0].set_title('Perceptron - Erros por Iteração', fontsize=14)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xticks(range(1, len(perceptron.errors_history) + 1))
    
    # Gráfico Adaline
    axes[1].plot(range(1, len(adaline.mse_history) + 1), 
                 adaline.mse_history, 
                 marker='s', 
                 color='red', 
                 linewidth=2,
                 markersize=8)
    axes[1].set_xlabel('Iteração', fontsize=12)
    axes[1].set_ylabel('MSE (Erro Quadrático Médio)', fontsize=12)
    axes[1].set_title('Adaline - MSE por Iteração', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks(range(1, len(adaline.mse_history) + 1))
    
    plt.tight_layout()
    plt.savefig(f'erro_treinamento_{gate}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nGráfico salvo como: erro_treinamento_{gate}.png")

print(f"\n{'=' * 80}")
print("ANÁLISE FINAL")
print(f"{'=' * 80}")
