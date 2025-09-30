use ndarray::{Array1, Array2, s};
use csv::Reader;
use rand::prelude::*;
use std::collections::HashMap;
use std::error::Error;
use std::fs::File;

#[derive(Debug, Clone)]
struct TitanicRecord {
    survived: f64,
    age: Option<f64>,
    fare: Option<f64>,
    sex: String,
    pclass: i32,
}

#[derive(Debug)]
struct Dataset {
    features: Array2<f64>,
    targets: Array1<f64>,
    feature_names: Vec<String>,
}

fn load_titanic_data(filepath: &str) -> Result<Vec<TitanicRecord>, Box<dyn Error>> {
    let file = File::open(filepath)?;
    let mut reader = Reader::from_reader(file);
    let mut records = Vec::new();

    for result in reader.deserialize(){
        let record: HashMap<String, String> = result?;

        let titanic_record = TitanicRecord {
            survived: record.get("Survived")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0),
            age: record.get("Age")
                .and_then(|s| s.parse().ok()),
            fare: record.get("Fare")
                .and_then(|s| s.parse().ok()),
            sex: record.get("Sex")
                .unwrap_or(&"".to_string()).to_string()
                .clone(),
            pclass: record.get("Pclass")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0),
        };

        records.push(titanic_record);
    }
    print!("Loaded {} records from dataset", records.len());
    Ok(records)
}

fn check_missing_valued(data: &[TitanicRecord]) {
    let missing_age = data.iter().filter(|r| r.age.is_none()).count();
    let missing_fare = data.iter().filter(|r| r.fare.is_none()).count();
    println!("missing age: {}, missing fare: {}", missing_age, missing_fare);
}

fn calculate_mean_age(data: &[TitanicRecord]) -> f64 {
    let ages: Vec<f64> = data.iter()
        .filter_map(|r| r.age)
        .collect();

    if ages.is_empty() {
        29.7
    } else {
        ages.iter().sum::<f64>() / ages.len() as f64
    }
}

fn calculate_mean_fare(data: &[TitanicRecord]) -> f64 {
    let fares: Vec<f64> = data.iter()
        .filter_map(|r| r.fare)
        .collect();

    if fares.is_empty() {
        32.2
    } else {
        fares.iter().sum::<f64>() / fares.len() as f64
    }
}
fn apply_log_transformation(fare: f64) -> f64 {
    (fare + 1.0).ln()
}

fn create_one_hot_encoding(sex: &str) -> (f64, f64) {
    match sex {
        "male" => (1.0, 0.0),
        "female" => (0.0, 1.0),
        _ => (0.0, 0.0),
    }
}

fn encode_passenger_class(pclass: i32) -> (f64, f64, f64) {
    match pclass {
        1 => (1.0, 0.0, 0.0),
        2 => (0.0, 1.0, 0.0),
        3 => (0.0, 0.0, 1.0),
        _ => (0.0, 0.0, 0.0),
    }
}

fn create_dataset(records: Vec<TitanicRecord>) -> Dataset {
    let mean_age = calculate_mean_age(&records);
    let mean_fare = calculate_mean_fare(&records);
    
    let n_samples = records.len();
    let feature_names = vec![
        "Age".to_string(),
        "LogFare".to_string(),
        "Sex_male".to_string(),
        "Sex_female".to_string(),
        "Pclass_1".to_string(),
        "Pclass_2".to_string(),
        "Pclass_3".to_string(),
    ];
    
    let n_features = feature_names.len();
    let mut features = Array2::zeros((n_samples, n_features));
    let mut targets = Array1::zeros(n_samples);
    
    for (i, record) in records.iter().enumerate() {
        let age = record.age.unwrap_or(mean_age);
        features[[i, 0]] = age;
        
        let fare = record.fare.unwrap_or(mean_fare);
        features[[i, 1]] = apply_log_transformation(fare);
        
        let (sex_male, sex_female) = create_one_hot_encoding(&record.sex);
        features[[i, 2]] = sex_male;
        features[[i, 3]] = sex_female;
        
        let (pclass_1, pclass_2, pclass_3) = encode_passenger_class(record.pclass);
        features[[i, 4]] = pclass_1;
        features[[i, 5]] = pclass_2;
        features[[i, 6]] = pclass_3;
        
        targets[i] = record.survived;
    }
    
    Dataset {
        features,
        targets,
        feature_names,
    }
}

fn initialize_weights(n_features: usize) -> Array1<f64> {
    let mut rng = StdRng::seed_from_u64(42);
    Array1::from_shape_fn(n_features, |_| rng.random::<f64>() * 0.5)
}

fn normalize_features(features: &mut Array2<f64>) {
    for j in 0..features.ncols() {
        let column = features.column(j);
        let max_val = column.fold(0.0_f64, |acc, &x| acc.max(x.abs()));
        if max_val > 0.0 {
            for i in 0..features.nrows() {
                features[[i, j]] /= max_val;
            }
        }
    }
}

fn make_prediction(features: &Array2<f64>, coeffs: &Array1<f64>) -> Array1<f64> {
    let linear_output = features.dot(coeffs);
    linear_output.mapv(|x| 1.0 / (1.0 + (-x).exp()))
}

fn calculate_loss(features: &Array2<f64>, targets: &Array1<f64>, coeffs: &Array1<f64>) -> f64 {
    let predictions = make_prediction(features, coeffs);
    let errors = &predictions - targets;
    errors.mapv(|x| x.abs()).mean().unwrap()
}

fn gradient_descent_step(
    features: &Array2<f64>,
    targets: &Array1<f64>,
    coeffs: &mut Array1<f64>,
    learning_rate: f64,
) -> f64 {
    let predictions = make_prediction(features, coeffs);
    let loss = (predictions.clone() - targets).mapv(|x| x.abs()).mean().unwrap();
    
    let errors = &predictions - targets;
    let gradients = features.t().dot(&errors) / features.nrows() as f64;
    
    *coeffs = &*coeffs - &(gradients * learning_rate);
    
    loss
}

fn split_dataset(dataset: Dataset, train_ratio: f64, val_ratio: f64) 
    -> (Array2<f64>, Array1<f64>, Array2<f64>, Array1<f64>, Array2<f64>, Array1<f64>) {
    
    let n_samples = dataset.features.nrows();
    let n_train = (n_samples as f64 * train_ratio) as usize;
    let n_val = (n_samples as f64 * val_ratio) as usize;
    
    let train_features = dataset.features.slice(s![0..n_train, ..]).to_owned();
    let train_targets = dataset.targets.slice(s![0..n_train]).to_owned();
    
    let val_features = dataset.features.slice(s![n_train..n_train+n_val, ..]).to_owned();
    let val_targets = dataset.targets.slice(s![n_train..n_train+n_val]).to_owned();
    
    let test_features = dataset.features.slice(s![n_train+n_val.., ..]).to_owned();
    let test_targets = dataset.targets.slice(s![n_train+n_val..]).to_owned();
    
    (train_features, train_targets, val_features, val_targets, test_features, test_targets)
}

fn train_model(
    train_features: &Array2<f64>,
    train_targets: &Array1<f64>,
    val_features: &Array2<f64>,
    val_targets: &Array1<f64>,
    mut coeffs: Array1<f64>,
    learning_rate: f64,
    epochs: usize,
) -> Array1<f64> {
    
    println!("starting training for {} epochs...", epochs);
    
    for epoch in 0..epochs {
        let train_loss = gradient_descent_step(
            train_features,
            train_targets,
            &mut coeffs,
            learning_rate
        );
        
        if (epoch + 1) % 10 == 0 || epoch == 0 {
            let val_loss = calculate_loss(val_features, val_targets, &coeffs);
            println!("epoch {}: train loss = {:.4}, val loss = {:.4}", 
                    epoch + 1, train_loss, val_loss);
        }
    }
    
    coeffs
}

fn calculate_accuracy(
    features: &Array2<f64>,
    targets: &Array1<f64>,
    coeffs: &Array1<f64>
) -> f64 {
    let predictions = make_prediction(features, coeffs);
    let predicted_labels = predictions.mapv(|x| if x >= 0.5 { 1.0 } else { 0.0 });
    
    let correct = predicted_labels.iter()
        .zip(targets.iter())
        .filter(|(pred, actual)| **pred == **actual)
        .count();
    
    correct as f64 / targets.len() as f64
}

fn create_synthetic_titanic_data(n_samples: usize) -> Vec<TitanicRecord> {
    let mut rng = StdRng::seed_from_u64(42);
    let mut records = Vec::new();
    
    for _ in 0..n_samples {
        let age = Some(rng.random_range(1.0..80.0));
        let fare = Some(rng.random_range(5.0..500.0));
        let sex = if rng.random::<f64>() > 0.5 { "male".to_string() } else { "female".to_string() };
        let pclass = rng.random_range(1..=3);
        
        let survival_prob = match (&sex, pclass) {
            (s, 1) if s == "female" => 0.95,
            (s, 2) if s == "female" => 0.85,
            (s, 3) if s == "female" => 0.60,
            (_, 1) => 0.40,
            (_, 2) => 0.20,
            (_, 3) => 0.15,
            _ => 0.15,
        };
        
        let survived = if rng.random::<f64>() < survival_prob { 1.0 } else { 0.0 };
        
        records.push(TitanicRecord {
            survived,
            age,
            fare,
            sex,
            pclass,
        });
    }
    
    records
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("creating neural network from scratch");
    
    let records = create_synthetic_titanic_data(891);
    
    check_missing_valued(&records);
    
    let dataset = create_dataset(records);
    let mut normalized_dataset = dataset;
    normalize_features(&mut normalized_dataset.features);
    
    let coeffs = initialize_weights(normalized_dataset.features.ncols());
    
    let (train_features, train_targets, val_features, val_targets, test_features, test_targets) = 
        split_dataset(normalized_dataset, 0.6, 0.2);
    
    let trained_coeffs = train_model(
        &train_features,
        &train_targets,
        &val_features,
        &val_targets,
        coeffs,
        0.1,
        100
    );
    
    let test_accuracy = calculate_accuracy(&test_features, &test_targets, &trained_coeffs);
    println!("final test accuracy: {:.2}%", test_accuracy * 100.0);
    
    let sample_predictions = make_prediction(&test_features.slice(s![0..5, ..]).to_owned(), &trained_coeffs);
    println!("sample predictions: {:?}", sample_predictions);
    println!("actual values: {:?}", test_targets.slice(s![0..5]));
    
    Ok(())
}