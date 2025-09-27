use ndarray::{Array1, Array2, Axis, s};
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Loading Titanic dataset...");

    // Call your function (assuming titanic.csv is in project root)
    let records = load_titanic_data("titanic.csv")?;

    // Print how many records were loaded
    println!("Number of records: {}", records.len());

    // You can also inspect the first few rows
    for record in records.iter().take(5) {
        println!("{:?}", record);
    }

    Ok(())
}