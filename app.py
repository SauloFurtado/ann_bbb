"""Aplicação web para treinamento e avaliação de redes MLP de regressão.
Execute com: streamlit run app.py
"""
import hashlib
import io
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

AUTO = "Divisão automática (um CSV)"
DOIS = "Arquivos independentes de treino e teste (dois CSVs)"
COLUNA = "Divisão por coluna identificadora (um CSV)"
SEPARADORES = {"Automático": None, "Vírgula (,)": ",", "Ponto e vírgula (;)": ";", "Tabulação": "\t", "Barra vertical (|)": "|"}


def converter_camadas(texto):
    partes = [p.strip() for p in texto.split(",") if p.strip()]
    try:
        camadas = tuple(int(p) for p in partes)
    except ValueError as exc:
        raise ValueError("Informe números inteiros separados por vírgula, por exemplo 100, 50.") from exc
    if not camadas or any(n <= 0 for n in camadas):
        raise ValueError("Informe ao menos uma camada, com número positivo de neurônios.")
    return camadas


def carregar_csv(conteudo, separador="Automático", decimal=".", codificacao="utf-8-sig"):
    if len(conteudo) > 50 * 1024**2:
        raise ValueError("O arquivo excede o limite de 50 MB.")
    sep = SEPARADORES[separador]
    opcoes = {"sep": sep, "decimal": decimal, "encoding": codificacao}
    if sep is None:
        opcoes["engine"] = "python"
    dados = pd.read_csv(io.BytesIO(conteudo), **opcoes)
    if dados.empty or len(dados.columns) < 2:
        raise ValueError("O CSV precisa conter registros e pelo menos duas colunas. Confira o separador.")
    return dados


def normalizar_rotulos(serie):
    return serie.astype("string").str.strip().str.casefold().replace("", pd.NA)


def separar_por_coluna(dados, coluna, rotulo_treino, rotulo_teste, ignorar_outros=False):
    if rotulo_treino == rotulo_teste:
        raise ValueError("Selecione identificadores diferentes para treino e teste.")
    rotulos = normalizar_rotulos(dados[coluna])
    mascara_treino = rotulos.eq(rotulo_treino).fillna(False)
    mascara_teste = rotulos.eq(rotulo_teste).fillna(False)
    outros = int((~(mascara_treino | mascara_teste)).sum())
    if outros and not ignorar_outros:
        raise ValueError(f"Há {outros} amostras sem um dos dois identificadores selecionados. Corrija o CSV ou autorize a exclusão explícita.")
    treino = dados.loc[mascara_treino].drop(columns=[coluna]).copy()
    teste = dados.loc[mascara_teste].drop(columns=[coluna]).copy()
    return treino, teste, outros


def limpar_alvo(dados, alvo):
    dados = dados.copy()
    dados[alvo] = pd.to_numeric(dados[alvo], errors="coerce").replace([np.inf, -np.inf], np.nan)
    validos = dados[alvo].notna()
    return dados.loc[validos].copy(), int((~validos).sum())


def preparar_particoes(metodo, dados, dados_teste, entradas, alvo, proporcao=0.2, seed=42):
    """A divisão explícita é preservada; somente a modalidade AUTO usa train_test_split."""
    cols = [*entradas, alvo]
    if not entradas or alvo in entradas or len(set(entradas)) != len(entradas):
        raise ValueError("Selecione entradas distintas e diferentes do alvo.")
    faltantes = [c for c in cols if c not in dados.columns]
    if faltantes:
        raise ValueError(f"Colunas ausentes no treino: {', '.join(faltantes)}")
    if metodo == AUTO:
        validos, removidos = limpar_alvo(dados[cols], alvo)
        if len(validos) < 3:
            raise ValueError("São necessárias mais amostras válidas para separar treino e teste.")
        treino, teste = train_test_split(validos, test_size=proporcao, random_state=seed)
        exclusoes = {"antes_da_divisao": removidos, "treino": 0, "teste": 0}
    elif metodo in (DOIS, COLUNA):
        if dados_teste is None:
            raise ValueError("Conjunto de teste não informado.")
        faltantes = [c for c in cols if c not in dados_teste.columns]
        if faltantes:
            raise ValueError(f"Colunas ausentes no teste: {', '.join(faltantes)}")
        treino, rem_treino = limpar_alvo(dados[cols], alvo)
        teste, rem_teste = limpar_alvo(dados_teste[cols], alvo)
        exclusoes = {"antes_da_divisao": 0, "treino": rem_treino, "teste": rem_teste}
    else:
        raise ValueError("Método de divisão desconhecido.")
    if len(treino) < 2 or len(teste) < 2:
        raise ValueError("São necessárias pelo menos duas amostras válidas em cada conjunto para calcular R². Use uma base maior para resultados confiáveis.")
    return treino, teste, exclusoes


def construir_pipeline(X_treino, parametros):
    # A seleção de tipos e o ajuste dos transformadores usam apenas o treino.
    numericas = X_treino.select_dtypes(include="number").columns.tolist()
    categoricas = [c for c in X_treino.columns if c not in numericas]
    transformadores = []
    if numericas:
        transformadores.append(("numericas", Pipeline([
            ("preenchimento", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("padronizacao", StandardScaler()),
        ]), numericas))
    if categoricas:
        transformadores.append(("categoricas", Pipeline([
            ("preenchimento", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("codificacao", OneHotEncoder(handle_unknown="ignore")),
        ]), categoricas))
    return Pipeline([
        ("preprocessamento", ColumnTransformer(transformadores, remainder="drop")),
        ("modelo", MLPRegressor(**parametros)),
    ])


def executar_experimento(treino, teste, entradas, alvo, parametros):
    X_treino, X_teste = treino[entradas].copy(), teste[entradas].copy()
    y_treino, y_teste = treino[alvo], teste[alvo]
    if parametros["loss"] == "poisson" and ((y_treino < 0).any() or (y_teste < 0).any()):
        raise ValueError("A perda Poisson exige valores-alvo não negativos no treino e no teste.")
    if parametros.get("early_stopping") and parametros["solver"] in ("adam", "sgd"):
        n_val = int(np.ceil(len(treino) * parametros.get("validation_fraction", 0.1)))
        if n_val < 2 or len(treino) - n_val < 2:
            raise ValueError("A validação interna precisa de pelo menos duas amostras em cada subconjunto. Aumente a base ou desative early_stopping.")
    # Validação explícita de tipos entre arquivos; sem ajustar parâmetros ao teste.
    for c in X_treino.columns:
        if pd.api.types.is_numeric_dtype(X_treino[c]):
            for X in (X_treino, X_teste):
                original = X[c]
                convertido = pd.to_numeric(original, errors="coerce")
                if (original.notna() & convertido.isna()).any():
                    raise ValueError(f"A coluna '{c}' é numérica no treino, mas contém texto incompatível no teste. Confira a leitura do CSV.")
                X[c] = convertido.replace([np.inf, -np.inf], np.nan)
        else:
            # OneHotEncoder exige tipos homogêneos dentro de cada coluna.
            for X in (X_treino, X_teste):
                X[c] = X[c].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
        if X_treino[c].isna().all():
            raise ValueError(f"A variável '{c}' não possui valores válidos no treino. Remova-a das entradas.")
    pipeline = construir_pipeline(X_treino, parametros)
    inicio = time.perf_counter()
    with warnings.catch_warnings(record=True) as alertas:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(X_treino, y_treino)
    duracao = time.perf_counter() - inicio
    previsoes = pipeline.predict(X_teste)
    modelo = pipeline.named_steps["modelo"]
    resultados = pd.DataFrame({"indice_csv": y_teste.index, "valor_real": y_teste.to_numpy(), "valor_previsto": previsoes})
    resultados["erro"] = resultados["valor_real"] - resultados["valor_previsto"]
    metricas = {"mae": float(mean_absolute_error(y_teste, previsoes)),
                "rmse": float(np.sqrt(mean_squared_error(y_teste, previsoes))),
                "r2": float(r2_score(y_teste, previsoes)),
                "iteracoes": int(modelo.n_iter_), "tempo_treinamento_s": duracao}
    return pipeline, resultados, metricas, [str(a.message) for a in alertas], modelo


def main():
    import streamlit as st
    st.set_page_config(page_title="Treinamento de MLP para Regressão", page_icon="🧠", layout="wide")
    st.title("🧠 Rede neural MLP para regressão")
    st.write("Importe dados, configure os hiperparâmetros e avalie a rede neural MLPRegressor.")
    st.subheader("1. Metodologia e importação dos dados")
    metodo = st.radio("Como deseja separar os conjuntos de treino e teste?", [AUTO, DOIS, COLUNA])

    def upload(label, key):
        arquivo = st.file_uploader(label, type=["csv"], key=f"arquivo_{key}", max_upload_size=500)
        with st.expander(f"Configurações de leitura: {label}"):
            a, b, c = st.columns(3)
            sep = a.selectbox("Separador", list(SEPARADORES), key=f"sep_{key}")
            decimal = b.selectbox("Separador decimal", [".", ","], key=f"dec_{key}")
            enc = c.selectbox("Codificação", ["utf-8-sig", "latin-1", "cp1252"], key=f"enc_{key}")
        if arquivo is None:
            return None, None
        conteudo = arquivo.getvalue()
        dados = carregar_csv(conteudo, sep, decimal, enc)
        info = {"nome": arquivo.name, "sha256": hashlib.sha256(conteudo).hexdigest(),
                "separador": sep, "decimal": decimal, "codificacao": enc, "linhas": len(dados)}
        return dados, info

    try:
        if metodo == DOIS:
            c1, c2 = st.columns(2)
            with c1:
                dados, info1 = upload("CSV de treinamento", "treino")
            with c2:
                dados_teste, info2 = upload("CSV de teste", "teste")
            if dados is None or dados_teste is None:
                st.info("Envie os dois arquivos para continuar.")
                st.stop()
            arquivos = [info1, info2]
            if info1["sha256"] == info2["sha256"]:
                st.warning("Os dois arquivos são idênticos. Confira a independência do conjunto de teste.")
        else:
            dados, info1 = upload("Arquivo de dados CSV", "unico")
            if dados is None:
                st.info("Envie um arquivo CSV para iniciar.")
                st.stop()
            dados_teste = None
            arquivos = [info1]
    except Exception as erro:
        st.error(f"Não foi possível ler o CSV: {erro}")
        st.stop()

    identificacao = None
    if metodo == COLUNA:
        st.caption("Selecione a coluna que identifica as amostras e os valores existentes no CSV. Espaços externos e diferenças de maiúsculas/minúsculas são ignorados.")
        coluna = st.selectbox("Coluna identificadora", list(dados.columns), index=len(dados.columns)-1)
        rotulos = normalizar_rotulos(dados[coluna])
        valores = rotulos.dropna().unique().tolist()
        if len(valores) < 2:
            st.error("A coluna precisa possuir ao menos dois identificadores distintos.")
            st.stop()
        treino_padrao = next((v for v in ("treino", "treinamento", "train", "training") if v in valores), valores[0])
        rt = st.selectbox("Identificador de treinamento", valores, index=valores.index(treino_padrao))
        opcoes_teste = [v for v in valores if v != rt]
        teste_padrao = next((v for v in ("teste", "test", "testing") if v in opcoes_teste), opcoes_teste[0])
        rs = st.selectbox("Identificador de teste", opcoes_teste, index=opcoes_teste.index(teste_padrao))
        outros = int((~rotulos.isin([rt, rs])).sum())
        ignorar = False
        if outros:
            st.warning(f"{outros} amostras têm identificadores diferentes ou ausentes.")
            ignorar = st.checkbox("Excluir essas amostras explicitamente", value=False)
        try:
            dados, dados_teste, excluidas = separar_por_coluna(dados, coluna, rt, rs, ignorar)
        except ValueError as erro:
            st.error(str(erro))
            st.stop()
        identificacao = {"coluna": coluna, "treino": rt, "teste": rs, "amostras_excluidas": excluidas}
        st.info(f"A coluna '{coluna}' não será utilizada como entrada ou alvo da rede.")

    st.subheader("2. Visualização dos dados")
    def mostrar_dados(titulo, df):
        st.markdown(f"**{titulo}**")
        a, b, c = st.columns(3)
        a.metric("Amostras", len(df)); b.metric("Colunas", len(df.columns)); c.metric("Valores ausentes", int(df.isna().sum().sum()))
        st.dataframe(df.head(20), width="stretch")
    if dados_teste is None:
        mostrar_dados("Conjunto de dados", dados)
        disponiveis = list(dados.columns)
    else:
        a, b = st.columns(2)
        with a:
            mostrar_dados("Treinamento", dados)
        with b:
            mostrar_dados("Teste", dados_teste)
        disponiveis = [c for c in dados.columns if c in dados_teste.columns]
        exclusivas = (set(dados.columns) | set(dados_teste.columns)) - set(disponiveis)
        if exclusivas:
            st.warning("Colunas não compartilhadas entre os conjuntos serão indisponíveis para seleção: " + ", ".join(sorted(exclusivas)))
    if len(disponiveis) < 2:
        st.error("Os dados precisam possuir ao menos duas colunas elegíveis: entrada e alvo.")
        st.stop()

    st.subheader("3. Seleção das variáveis")
    alvo = st.selectbox("Variável-alvo (saída)", disponiveis, index=len(disponiveis)-1)
    opcoes = [c for c in disponiveis if c != alvo]
    entradas = st.multiselect("Variáveis de entrada", opcoes, default=opcoes)
    if not entradas:
        st.warning("Selecione pelo menos uma variável de entrada.")
        st.stop()

    st.subheader("4. Configuração da rede neural")
    st.caption("Valores iniciais do MLPRegressor, exceto a semente 42, adotada para favorecer a reprodutibilidade.")
    a, b = st.columns(2)
    with a:
        loss = st.selectbox("Função de perda (loss)", ["squared_error", "poisson"], help="Poisson exige alvo não negativo.")
        activation = st.selectbox("Função de ativação (activation)", ["identity", "logistic", "tanh", "relu"], index=3)
        solver = st.selectbox("Otimizador (solver)", ["adam", "sgd", "lbfgs"])
        camadas = st.text_input("Camadas ocultas (hidden_layer_sizes)", "100", help="Ex.: 100, 50 para duas camadas ocultas.")
    with b:
        alpha = st.number_input("Regularização L2 (alpha)", min_value=0.0, value=0.0001, format="%.8f")
        max_iter = st.number_input("Máximo de iterações (max_iter)", min_value=1, value=200, step=50)
        tol = st.number_input("Tolerância (tol)", min_value=0.0, value=0.0001, format="%.8f")
        seed = int(st.number_input("Semente aleatória (random_state)", min_value=0, max_value=4294967295, value=42, step=1))
    especificos = {}
    with st.expander("Parâmetros avançados"):
        if solver in ("adam", "sgd"):
            a, b = st.columns(2)
            with a:
                lote_auto = st.checkbox("Tamanho do lote automático (batch_size)", value=True)
                lote = "auto" if lote_auto else int(st.number_input("Tamanho do lote", min_value=1, value=32, step=1))
                lr_init = st.number_input("Taxa de aprendizado inicial (learning_rate_init)", min_value=1e-10, value=0.001, format="%.10f")
                shuffle = st.checkbox("Embaralhar registros (shuffle)", value=True)
            with b:
                early = st.checkbox("Interrupção antecipada (early_stopping)", value=False)
                n_no_change = int(st.number_input("Iterações sem melhoria (n_iter_no_change)", min_value=1, value=10, step=1))
                val_fraction = st.slider("Fração de validação interna (validation_fraction)", 0.05, 0.40, 0.10, 0.05) if early else 0.1
                if early:
                    st.caption("A validação interna é retirada apenas do conjunto de treino; o teste externo permanece separado.")
            especificos.update(batch_size=lote, learning_rate_init=lr_init, shuffle=shuffle, early_stopping=early, n_iter_no_change=n_no_change, validation_fraction=val_fraction)
        if solver == "sgd":
            lr = st.selectbox("Estratégia da taxa de aprendizado (learning_rate)", ["constant", "invscaling", "adaptive"])
            power = st.number_input("Expoente (power_t)", min_value=0.0, value=0.5, step=0.05) if lr == "invscaling" else 0.5
            momentum = st.slider("Momentum", 0.0, 1.0, 0.9, 0.05)
            nesterov = st.checkbox("Momentum de Nesterov (nesterovs_momentum)", value=True) if momentum > 0 else False
            especificos.update(learning_rate=lr, power_t=power, momentum=momentum, nesterovs_momentum=nesterov)
        elif solver == "adam":
            a, b, c = st.columns(3)
            especificos.update(beta_1=a.number_input("Beta 1", min_value=0.0, max_value=0.999999, value=0.9, format="%.6f"),
                               beta_2=b.number_input("Beta 2", min_value=0.0, max_value=0.999999, value=0.999, format="%.6f"),
                               epsilon=c.number_input("Epsilon", min_value=1e-12, value=1e-8, format="%.12f"))
        else:
            especificos["max_fun"] = int(st.number_input("Máximo de chamadas da função (max_fun)", min_value=1, value=15000, step=1000))
        especificos["verbose"] = st.checkbox("Exibir detalhes do treinamento no console (verbose)", value=False)
        st.caption("Cada execução cria uma rede independente (warm_start=False).")

    st.subheader("5. Separação de treino e teste")
    proporcao = 0.2
    if metodo == AUTO:
        proporcao = st.slider("Fração destinada ao teste", 0.10, 0.50, 0.20, 0.05, format="%.2f")
        st.caption(f"{(1-proporcao):.0%} treino | {proporcao:.0%} teste. A divisão usa a semente selecionada.")
    else:
        st.info("A divisão definida no CSV será preservada. Nenhuma redistribuição aleatória será feita.")
    try:
        treino, teste, exclusoes = preparar_particoes(metodo, dados, dados_teste, entradas, alvo, proporcao, seed)
        parametros = {"loss": loss, "hidden_layer_sizes": converter_camadas(camadas), "activation": activation,
                      "solver": solver, "alpha": float(alpha), "max_iter": int(max_iter), "tol": float(tol),
                      "random_state": seed, **especificos}
    except ValueError as erro:
        st.error(str(erro))
        st.stop()
    total = len(treino) + len(teste)
    a, b, c = st.columns(3)
    a.metric("Treino válido", f"{len(treino)} ({len(treino)/total:.1%})")
    b.metric("Teste válido", f"{len(teste)} ({len(teste)/total:.1%})")
    c.metric("Total válido", total)
    if sum(exclusoes.values()):
        st.warning(f"{sum(exclusoes.values())} amostras removidas por alvo ausente, não numérico ou infinito: {exclusoes}.")
    if total < 10:
        st.warning("Base muito pequena: as métricas podem ser instáveis.")
    if teste[alvo].nunique() < 2:
        st.warning("O alvo de teste é constante; o R² não é informativo. O scikit-learn retorna um valor finito por padrão.")
    st.caption("O pré-processamento será ajustado somente ao conjunto de treinamento, sem usar o conjunto de teste.")
    config = {"metodologia": metodo, "arquivos": arquivos, "identificacao": identificacao,
              "variaveis_entrada": entradas, "variavel_alvo": alvo, "percentual_teste_solicitado": proporcao if metodo == AUTO else None,
              "n_treino": len(treino), "n_teste": len(teste), "exclusoes_alvo": exclusoes,
              "parametros": MLPRegressor(**parametros).get_params(),
              "versoes": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__, "streamlit": st.__version__, "joblib": joblib.__version__}}
    assinatura = hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if st.button("🚀 Treinar rede neural", type="primary", width="stretch"):
        st.session_state.pop("resultado_mlp", None)
        try:
            with st.spinner("Treinando a rede neural..."):
                pipeline, resultados, metricas, alertas, modelo = executar_experimento(treino, teste, entradas, alvo, parametros)
                buffer = io.BytesIO()
                joblib.dump(pipeline, buffer)
                st.session_state["resultado_mlp"] = {"assinatura": assinatura, "resultados": resultados,
                    "metricas": metricas, "alertas": alertas, "modelo_bytes": buffer.getvalue(),
                    "curva": getattr(modelo, "loss_curve_", None), "validacao": getattr(modelo, "validation_scores_", None),
                    "config": config}
        except Exception as erro:
            st.error(f"Falha no treinamento ou avaliação: {erro}")
    resultado = st.session_state.get("resultado_mlp")
    if resultado is None:
        return
    if resultado["assinatura"] != assinatura:
        st.info("Os dados ou parâmetros mudaram. Treine novamente para obter os resultados desta configuração.")
        return
    st.success("Treinamento concluído.")
    for alerta in resultado["alertas"]:
        st.warning(alerta)
    st.subheader("6. Resultados do conjunto de teste")
    m = resultado["metricas"]
    a, b, c, d, e = st.columns(5)
    a.metric("MAE", f"{m['mae']:.6f}"); b.metric("RMSE", f"{m['rmse']:.6f}"); c.metric("R²", f"{m['r2']:.6f}")
    d.metric("Iterações", m["iteracoes"]); e.metric("Tempo (s)", f"{m['tempo_treinamento_s']:.3f}")
    previsoes = resultado["resultados"]
    st.markdown("#### Valores reais e previstos")
    st.scatter_chart(previsoes, x="valor_real", y="valor_previsto")
    st.dataframe(previsoes, width="stretch")
    st.caption("indice_csv: índice original da linha no CSV, começando em zero, sem contar o cabeçalho. Nos arquivos independentes, refere-se ao arquivo de teste.")
    if resultado["curva"] is not None:
        st.markdown("#### Curva de perda do treinamento")
        curva = pd.DataFrame({"Perda": resultado["curva"]}, index=pd.RangeIndex(1, len(resultado["curva"])+1, name="Iteração"))
        st.line_chart(curva)
    else:
        st.caption("O otimizador L-BFGS não disponibiliza loss_curve_ no MLPRegressor.")
    if resultado["validacao"] is not None:
        st.markdown("#### R² da validação interna")
        st.line_chart(pd.DataFrame({"R²": resultado["validacao"]}, index=pd.RangeIndex(1, len(resultado["validacao"])+1, name="Iteração")))
    with st.expander("Configuração completa utilizada"):
        st.json(resultado["config"])
    st.subheader("7. Exportação")
    relatorio = {**m, **resultado["config"], "alertas": resultado["alertas"]}
    a, b, c = st.columns(3)
    a.download_button("Baixar previsões CSV", previsoes.to_csv(index=False).encode("utf-8-sig"), "previsoes_mlp.csv", "text/csv")
    b.download_button("Baixar modelo treinado", resultado["modelo_bytes"], "modelo_mlp.joblib", "application/octet-stream")
    c.download_button("Baixar relatório JSON", json.dumps(relatorio, ensure_ascii=False, indent=2, allow_nan=False), "relatorio_treinamento.json", "application/json")
    st.caption("O arquivo joblib contém o pipeline e a rede treinada. Carregue apenas arquivos joblib de origem confiável e use versões compatíveis das bibliotecas.")


if __name__ == "__main__":
    main()
