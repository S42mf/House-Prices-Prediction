  # House-Prices-Prediction
Kaggleの「House Prices - Advanced Regression Techniques」コンペティションを題材に、データ前処理の自動化と特徴量エンジニアリングによる精度向上を検証したプロジェクトである。

1. プロジェクト概要

     79種類の説明変数を持つデータセットを用い、住宅の販売価格を予測する回帰タスクである。特に"適切な前処理の自動化"と"特徴量エンジニアリングによる精度向上"に主眼を置いて実装した。

2. 実装のハイライト
   
■汎用的な前処理パイプラインの構築
   
   データの型を自動判定し、欠損値補完からエンコーディングまでを一括で行う自作関数を実装した。これにより、新しいデータセットに対しても柔軟かつ高速に前処理を適用可能となった。
<details><summary>実装したコードを表示（クリックで展開）</summary>

    def get_universal_processor(train_df, cat_none_cols=None):
    # データの方(Dtype）を判断し、どの列にどの処理を適用するかを判断
    if cat_none_cols is None:
        cat_none_cols = []
    # 1. 自動で列を分類
    num_cols = train_df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    all_cat_cols = train_df.select_dtypes(include=['object']).columns.tolist()
    cat_mode_cols = [c for c in all_cat_cols if c not in cat_none_cols]

    # 2. 処理の定義
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median'))
    ])

    cat_none_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='None')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    cat_mode_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    # 3. 統合（ColumnTransformer）
    preprocessor = ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat_none', cat_none_pipeline, cat_none_cols),
        ('cat_mode', cat_mode_pipeline, cat_mode_cols)
    ], remainder='passthrough')

    return preprocessor
   
</details>
        ■戦略的な特徴量エンジニアリング
          精度向上のため、ドメイン知識に基づいた以下の処理を行った。



          
          ➀外れ値の除去: 面積（GrLivArea）と価格の相関から大きく外れる異常値を特定し、学習データから除く(以下図1参照)
               (コード) # GrLivArea（面積）が4000超で、かつSalePriceが30万ドル未満のデータを除去
                        train_df = train_df.drop(train_df[(train_df['GrLivArea']>4000) & (train_df['SalePrice']<300000)].index)

          ➁エンコーディング: カテゴリ変数ではあるものの、質の評価（Ex, Gd, TA...）は実質的に数値データとしてみなせるので、その順序を維持したまま数値（5, 4, 3...）に変換。
               (コード)#カテゴリ変数だけど順序に意味があるもの
                      # 質の高さを数値に変換
                       qual_map = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0}

          ➂ターゲットエンコーディング: 立地（Neighborhood）による価格差を捉えるため、エリア別の中央値を特徴量として抽出。
               (コード)# 学習データでエリアごとの中央値を計算
                       nan_median = train_df.groupby('Neighborhood')[target_col].median()


          ➃目的変数について学習と予測の両段階で対数変換を用いて適切に管理
               (コード)
               学習段階　　# 目的変数（SalePrice）を対数スケールに変換
              　　　　　　 train_df['SalePrice'] = np.log1p(train_df['SalePrice'])
               予測段階　　
              　　　　　　 # 5つのモデルの平均（対数スケール）を計算
             　　　　　　  mean_preds_log = np.mean(preds_log, axis=0)
             　　　　　　  # 指数変換（exp(x) - 1）で元の金額スケールに戻す
              　　　　　　 final_preds = np.expm1(mean_preds_log)

          

<img width="512" height="392" alt="スクリーンショット 2026-02-27 153712" src="https://github.com/user-attachments/assets/6049b108-1e48-44d9-b5af-9f45c6521587" />

図1　GrLivAreaの分布

4. 分析結果
     使用モデル: LightGBM 

     評価指標: RMSLE (Root Mean Squared Logarithmic Error)

     特徴量重要度: 分析の結果、建物の全体的な品質（OverallQual）と居住面積（GrLivArea）が最も予測に寄与していることが確認された。
     <img width="552" height="379" alt="FI" src="https://github.com/user-attachments/assets/dcd6e1f8-eb77-443f-bd3f-71baf5b04ecb" />

    図2　特徴量重要度

   ## ディレクトリ構成
- `01_EDA_and_Visualization.ipynb`: 
    - データの可視化
- `02_Model_Training_and_Inference.ipynb`: 
    - 自作パイプラインを用いた前処理、LightGBMによる学習、K-Fold交差検証、最終予測。
- `README.md`: 本プロジェクトの解説資料
- `submission.csv`: 最終的な予測出力ファイル
