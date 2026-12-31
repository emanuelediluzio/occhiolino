import XCTest

final class ControllaTests: XCTestCase {
    let safari = XCUIApplication(bundleIdentifier: "com.apple.mobilesafari")

    func shot(_ name: String) {
        let a = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        a.name = name; a.lifetime = .keepAlways; add(a)
    }

    func testVerdetti() throws {
        continueAfterFailure = false
        safari.launch()
        safari.open(URL(string: "http://127.0.0.1:8778")!)
        let web = safari.webViews.firstMatch
        let product = web.buttons["Snack fritti"]
        XCTAssert(product.waitForExistence(timeout: 30), "prodotto non trovato")
        shot("1-apertura")
        product.tap()
        let tab = web.descendants(matching: .any).matching(NSPredicate(format: "label == 'Controlla'")).firstMatch
        XCTAssert(tab.waitForExistence(timeout: 10)); tab.tap()
        shot("2-controlla")
        for (i, expected) in ["NOK", "OK"].enumerated() {
            web.buttons["Scegli foto"].tap()
            let library = safari.descendants(matching: .any).matching(NSPredicate(format: "label IN {'Libreria foto', 'Photo Library'}")).firstMatch
            XCTAssert(library.waitForExistence(timeout: 10)); library.tap()
            let photos = safari.images.matching(identifier: "PXGGridLayout-Info")
            XCTAssert(photos.firstMatch.waitForExistence(timeout: 30))
            sleep(8); shot("3-selettore-\(i)")
            let all = photos.allElementsBoundByIndex
            print("FOTO", all.map { $0.label + " " + "\($0.frame.origin)" })
            let pick = all[i]                    // le piu' recenti per prime: difettoso, buono
            pick.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).tap()
            let done = safari.buttons.matching(NSPredicate(format: "label IN {'Aggiungi', 'Add', 'Fine', 'Done'}")).firstMatch
            if done.waitForExistence(timeout: 4) { done.tap() }
            let verdict = web.staticTexts[expected]
            let ok = verdict.waitForExistence(timeout: 60)
            sleep(1); shot("4-verdetto-\(expected)")
            XCTAssert(ok, "atteso \(expected)")
            let bar = safari.frame.height - 110      // la barra di Safari copre il fondo
            XCTAssert(verdict.frame.minY > 40 && verdict.frame.maxY < bar, "verdetto fuori dallo schermo: \(verdict.frame)")
        }
    }
}
