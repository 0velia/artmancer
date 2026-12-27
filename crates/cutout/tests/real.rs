//! With Google's own file. The numbers of every part were compared with Google's runner
//! (ai-edge-litert 2.5.0) too: the largest difference was 0.00001.
//!
//! `CUTOUT_MODEL=selfie_multiclass_256x256.tflite cargo test -p cutout --release -- --ignored`

use cutout::{Cutout, Wanted};

#[test]
#[ignore = "needs the model"]
fn finds_the_queen() {
    let model = std::env::var("CUTOUT_MODEL").expect("CUTOUT_MODEL");
    let cutout = Cutout::open(model.as_ref()).unwrap();
    let queen = image::open(concat!(env!("CARGO_MANIFEST_DIR"), "/../../site/img/queen.jpg")).unwrap().to_rgb8();
    let head = cutout.mask(&queen, Wanted::Head).unwrap().expect("a head");
    let hair = cutout.mask(&queen, Wanted::Hair).unwrap().expect("hair");
    let share = |x: f32, y: f32| ((x * queen.width() as f32) as u32, (y * queen.height() as f32) as u32);
    let (nose, armour) = (share(0.505, 0.25), share(0.5, 0.45));
    assert_eq!((head[nose][0], hair[nose][0]), (255, 0));
    assert_eq!((head[armour][0], hair[armour][0]), (0, 0));
}

#[test]
fn a_broken_file_is_an_error() {
    assert!(Cutout::read(&[]).is_err());
    assert!(Cutout::read(b"\xff\xff\xff\x7fTFL3").is_err());
    let mut mostly = vec![0; 64];
    mostly[4..8].copy_from_slice(b"TFL3");
    assert!(Cutout::read(&mostly).is_err());
}

/// `POSE_MODEL=pose_landmarker_heavy.task POSE_PICTURES="a.jpg;b.jpg" cargo test -p cutout
/// --release people -- --ignored --nocapture` writes what it found, to compare it.
#[test]
#[ignore = "needs the model"]
fn finds_people() {
    let model = std::env::var("POSE_MODEL").expect("POSE_MODEL");
    let people = cutout::People::open(model.as_ref()).unwrap();
    for file in std::env::var("POSE_PICTURES").expect("POSE_PICTURES").split(';') {
        let picture = image::open(file).unwrap().to_rgb8();
        let now = std::time::Instant::now();
        let all = people.find(&picture).unwrap();
        eprintln!("{file}: {} in {:?}", all.len(), now.elapsed());
        for (n, p) in all.iter().enumerate() {
            for i in 0..33 {
                println!("{file} {n} {i} {:?} {:?} {}", p.points[i], p.world[i], p.seen[i]);
            }
        }
    }
}
