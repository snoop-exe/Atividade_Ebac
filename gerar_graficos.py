import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


pd.set_option('display.width', None)
df = pd.read_csv('ecommerce_estatistica.csv')

# --- AJUSTE DE DADOS ---
df['Gênero'] = df['Gênero'].replace({
    'Sem gênero infantil': 'Unissex',
    'roupa para gordinha pluss P ao 52': 'Feminino'
})

df['Temporada'] = df['Temporada'].replace({
    'primavera-verão outono-inverno':'primavera/verão/outono/inverno',
    'primavera-verão - outono-inverno':'primavera/verão/outono/inverno',
    '2021': 'não definido'})

df['Qtd_Vendidos'] = pd.to_numeric(df['Qtd_Vendidos'], errors='coerce')

# --- FIGURA COM DOIS GRÁFICOS (BARRAS + PIZZA) ---
dados_agrupados = df.groupby('Gênero')['N_Avaliações_MinMax'].mean().to_frame()

# --- FIGURA COM 2X2 SUBPLOTS ---
fig, axs = plt.subplots(2, 3, figsize=(14,10))

# --- GRÁFICO DE BARRAS ---
frequencias_genero = df['Gênero'].value_counts()
axs[0,0].bar(frequencias_genero.index, frequencias_genero.values, width=0.5, color='orange', edgecolor='black')
axs[0,0].set_title('Quantidade por Gênero', fontsize=12)
axs[0,0].set_xlabel('Gênero')
axs[0,0].set_ylabel('Quantidade')
axs[0,0].tick_params(axis='x', rotation=50)

# --- GRÁFICO DE PIZZA ---
frequencias_temp = df['Temporada'].value_counts()
axs[0,1].pie(frequencias_temp.values, labels=frequencias_temp.index, autopct='%1.1f%%', startangle=90)
axs[0,1].set_title('Distribuição por Temporada', fontsize=12)

# --- HEATMAP ---
sns.heatmap(dados_agrupados, annot=True, cmap='YlGnBu', cbar=True, ax=axs[1,0])
axs[1,0].set_title('Mapa de Calor - N_Avaliações Normalizadas por Gênero', fontsize=12)
axs[1,0].set_xlabel('N_Avaliações_MinMax')
axs[1,0].set_ylabel('Gênero')

# --- GRÁFICO DE DISPERSÃO ---
axs[1,1].scatter(x=df['Preço'], y=df['Qtd_Vendidos'], color='purple', alpha=0.6)
axs[1,1].set_title('Dispersão: Preço vs Qtd_Vendidos', fontsize=12)
axs[1,1].set_xlabel('Preço')
axs[1,1].set_ylabel('Qtd_Vendidos')
axs[1,1].grid(True, alpha=0.5)
axs[1,1].legend(['Produtos'])

# -- GRÁFICO DE HISTOGRAMA ---
axs[1,2].hist(df['Preço'], bins=30, color='green', edgecolor='black', alpha=0.7)
axs[1,2].set_title('Histograma dos Preços', fontsize=12)
axs[1,2].set_xlabel('Preço')
axs[1,2].set_ylabel('Frequência')

# -- GRÁFICO DE DENSIDADE ---

sns.kdeplot(df['Qtd_Vendidos'], shade=True, color='skyblue', ax=axs[0,2])
axs[0,2].set_title('Distribuição de Qtd_Vendidos (Densidade)', fontsize=12)
axs[0,2].set_xlabel('Qtd_Vendidos')
axs[0,2].set_ylabel('Densidade')

# -- GRÁFICO REGRSSÃO --
plt.figure(figsize=(8,6))
sns.regplot(x='Preço', y='Nota_MinMax', data=df, scatter_kws={'color':'purple', 'alpha':0.6}, line_kws={'color':'red'})
plt.title('Regressão: Preço vs Nota_MinMax', fontsize=14)
plt.xlabel('Preço')
plt.ylabel('Nota_MinMax')
plt.grid(True, alpha=0.5)

# Ajusta layout
plt.tight_layout()
plt.show()